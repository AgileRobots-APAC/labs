"""Inference control API — the primary control plane (load/start/pause/unload).

Pause and instruction are additionally mirrored as ROS 2 topics for non-UI
producers; both planes converge on the same engine methods.
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, Field

from dependencies import get_engine, get_policy_contracts
from policies.checkpoint_manifests import CheckpointIncompatibleError, CheckpointProvenance
from services.checkpoint_stager import StageStatus
from services.inference_engine import EngineConflictError, ResetInterruptedError

router: APIRouter = APIRouter()


class LoadRequest(BaseModel):
    """Load/hot-swap a policy. ``type``/``checkpoint``/``kwargs`` come from the caller."""

    type: str
    checkpoint: str
    kwargs: dict[str, str] = Field(default_factory=dict)
    # Per-load operator override of a policy interface digest mismatch; never a config switch
    allow_contract_mismatch: bool = False


class StageRequest(BaseModel):
    """Stage a checkpoint ref (``local:<rel>`` / ``hub:<repo>@...``) into a policy's subfolder.

    ``type`` selects the per-policy subfolder the download lands in (``<root>/<type>/``).
    """

    type: str
    ref: str


class StageStatusResponse(BaseModel):
    """Pollable staging status. ``relative_ref`` (set on READY) is the value to pass to load."""

    type: str
    ref: str
    state: str
    relative_ref: str | None = None
    message: str | None = None


class InstructionRequest(BaseModel):
    """Set the live language instruction."""

    instruction: str


class PolicyInfo(BaseModel):
    """A policy type the engine can load, with the control rate its contract pins."""

    type: str
    control_rate_hz: float


class PolicyListResponse(BaseModel):
    """Every policy type known to the registry."""

    policies: list[PolicyInfo]


class Provenance(BaseModel):
    """The producing run, as a published checkpoint's manifest records it."""

    job_id: str
    dataset_manifest_digest: str
    step: int
    manifest_digest: str


class MismatchInfo(BaseModel):
    """A manifest field that differs from what the load requested."""

    field: str
    checkpoint: str
    requested: str
    overridable: bool


class IncompatibleCheckpoint(BaseModel):
    """409 body for a checkpoint trained for another policy family or interface."""

    detail: str
    overridable: bool  # allow_contract_mismatch would load it
    mismatches: list[MismatchInfo]


class AvailableCheckpoint(BaseModel):
    """A checkpoint already present under a policy's staging root.

    ``source`` is here so a future Hub listing extends this response instead of replacing it.
    """

    ref: str
    relative_ref: str
    source: str = "local"
    staged: bool
    provenance: Provenance | None = None


class AvailableCheckpointsResponse(BaseModel):
    """Loadable checkpoints discovered on disk for one policy type."""

    type: str
    checkpoints: list[AvailableCheckpoint]


class EngineStatus(BaseModel):
    """Current engine state and active policy."""

    state: str
    policy_type: str | None = None
    checkpoint: str | None = None
    instruction: str
    pause_reason: str | None = None


def _status() -> EngineStatus:
    engine = get_engine()
    active = engine.active_policy
    return EngineStatus(
        state=engine.state.value,
        policy_type=active[0] if active else None,
        checkpoint=active[1] if active else None,
        instruction=engine.instruction,
        pause_reason=engine.pause_reason,
    )


@router.get("/inference/status", response_model=EngineStatus)
def status() -> EngineStatus:
    """Return the engine state and active policy."""
    return _status()


@router.get("/inference/policies", response_model=PolicyListResponse)
def policies() -> PolicyListResponse:
    """List the loadable policy types so callers never hardcode them."""
    contracts = get_policy_contracts()
    return PolicyListResponse(
        policies=[
            PolicyInfo(type=policy_type, control_rate_hz=contract.policy.control_rate_hz)
            for policy_type, contract in sorted(contracts.items())
        ]
    )


def _stage_response(status: StageStatus) -> StageStatusResponse:
    return StageStatusResponse(
        type=status.policy_type,
        ref=status.ref,
        state=status.state.value,
        relative_ref=status.relative_ref,
        message=status.message,
    )


@router.post("/inference/checkpoints", response_model=StageStatusResponse)
def stage_checkpoint(req: StageRequest) -> StageStatusResponse:
    """Begin staging a checkpoint into the policy's subfolder; poll GET for completion.

    Staging (resolve + download-if-missing) is async so a multi-GB pull never blocks
    the control plane. Idempotent per (type, ref). On READY, use ``relative_ref`` in load.
    """
    try:
        status = get_engine().stage_checkpoint(req.type, req.ref)
    except Exception as e:
        logger.error(f"stage failed: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from e
    return _stage_response(status)


@router.get("/inference/checkpoints", response_model=StageStatusResponse)
def checkpoint_status(
    ref: str, policy_type: str = Query(..., alias="type", description="policy type")
) -> StageStatusResponse:
    """Poll the staging status of a previously staged (type, ref)."""
    status = get_engine().checkpoint_status(policy_type, ref)
    if status is None:
        raise HTTPException(status_code=404, detail=f"ref {ref!r} for type {policy_type!r} was never staged")
    return _stage_response(status)


@router.get("/inference/checkpoints/available", response_model=AvailableCheckpointsResponse)
def available_checkpoints(
    policy_type: str = Query(..., alias="type", description="policy type"),
) -> AvailableCheckpointsResponse:
    """List checkpoints already on disk for a policy type; the ``ref`` values are load-ready."""
    try:
        found = get_engine().available_checkpoints(policy_type)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return AvailableCheckpointsResponse(
        type=policy_type,
        checkpoints=[
            AvailableCheckpoint(
                ref=f"local:{c.relative_ref}",
                relative_ref=c.relative_ref,
                staged=c.staged,
                provenance=_provenance(c.provenance),
            )
            for c in found
        ],
    )


def _provenance(provenance: CheckpointProvenance | None) -> Provenance | None:
    if provenance is None:
        return None
    return Provenance(
        job_id=provenance.job_id,
        dataset_manifest_digest=provenance.dataset_manifest_digest,
        step=provenance.step,
        manifest_digest=provenance.manifest_digest,
    )


@router.post("/inference/load", response_model=EngineStatus, responses={409: {"model": IncompatibleCheckpoint}})
def load(req: LoadRequest) -> EngineStatus | JSONResponse:
    """Load or hot-swap a policy; leaves the engine PAUSED.

    ``checkpoint`` must be an already-staged ``relative_ref`` (POST /inference/checkpoints).
    Returns 409 if another load/unload is in progress, or if the checkpoint's manifest names another
    policy family or interface; that body names the differing fields and whether the override applies.
    """
    try:
        get_engine().load_policy(
            req.type, req.checkpoint, req.kwargs, allow_contract_mismatch=req.allow_contract_mismatch
        )
    except CheckpointIncompatibleError as e:
        body = IncompatibleCheckpoint(
            detail=str(e),
            overridable=e.overridable,
            mismatches=[MismatchInfo(**asdict(mismatch)) for mismatch in e.mismatches],
        )
        return JSONResponse(status_code=409, content=body.model_dump())
    except EngineConflictError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except Exception as e:
        logger.error(f"load failed: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from e
    return _status()


@router.post("/inference/start", response_model=EngineStatus)
def start() -> EngineStatus:
    """Acquire the coordinator and begin commanding the robot."""
    try:
        get_engine().start()
    except Exception as e:
        logger.error(f"start failed: {e}")
        raise HTTPException(status_code=409, detail=str(e)) from e
    return _status()


@router.post("/inference/pause", response_model=EngineStatus)
def pause() -> EngineStatus:
    """Instantly stop commanding; keep the policy loaded."""
    get_engine().pause()
    return _status()


@router.post("/inference/reset", response_model=EngineStatus)
def reset() -> EngineStatus:
    """Move every configured teleop device at its home target; leaves the engine PAUSED.

    Blocks until the move-to-home completes. 409 unless RUNNING or PAUSED.
    """
    try:
        get_engine().reset_robot()
    except ResetInterruptedError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except Exception as e:
        logger.error(f"reset failed: {e}")
        raise HTTPException(status_code=409, detail=str(e)) from e
    return _status()


@router.post("/inference/unload", response_model=EngineStatus)
def unload() -> EngineStatus:
    """Pause, release the coordinator, and drop the policy.

    Returns 409 if another load/unload is in progress (retry once it finishes); 500 if the
    coordinators cannot be stopped afterward, in which case the policy is still dropped and
    the engine is IDLE.
    """
    try:
        get_engine().unload()
    except EngineConflictError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except Exception as e:
        logger.error(f"unload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e
    return _status()


@router.post("/inference/instruction", response_model=EngineStatus)
def set_instruction(req: InstructionRequest) -> EngineStatus:
    """Update the live instruction fed to the policy."""
    get_engine().set_instruction(req.instruction)
    return _status()

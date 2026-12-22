"""Health/readiness endpoints for the inference service."""

from __future__ import annotations

from fastapi import APIRouter
from loguru import logger

from dependencies import get_config, get_engine, get_engine_node, get_policy_contracts
from models.health import HealthResponse
from services.readiness import PolicyReadiness, ReadinessChangeFilter, is_ready

router: APIRouter = APIRouter()
_readiness_changes = ReadinessChangeFilter()


@router.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    """Liveness: the process is up."""
    return HealthResponse(status="healthy")


@router.get("/readyz")
def readyz() -> dict[str, object]:
    """Readiness of the loaded policy, plus every known policy's inputs."""
    node = get_engine_node()
    max_age_s = get_config().checks.max_obs_age_s
    active = get_engine().active_policy
    active_type = active[0] if active else None

    policies: dict[str, PolicyReadiness] = {
        policy_type: node.input_readiness(contract.input_topics, max_age_s)
        for policy_type, contract in get_policy_contracts().items()
    }

    ready = is_ready(active_type, policies)
    report = {policy_type: readiness.as_dict() for policy_type, readiness in policies.items()}
    if _readiness_changes.changed(active_type, policies):
        if ready:
            logger.info("/readyz ready")
        else:
            logger.info(f"/readyz not ready; active={active_type}, policies={report}")
    return {"ready": ready, "active_policy": active_type, "policies": report}

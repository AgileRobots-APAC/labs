"""Load-time pre-flight checks for the LeRobot sidecar.

Each check fails loud when the deployment's config cannot match the checkpoint the engine asked to
load, so a misconfiguration surfaces at ``Load`` (a clean ``LoadReply(ok=False)``) instead of
silently feeding the policy the wrong data at ``Predict``. Checks are registered per phase and run
by ``LeRobotPolicyWrapper``:

- ``pre_load``: only the checkpoint files + config are available, so these run *before* the
  (multi-GB) weights load and can reject a bad config cheaply.
- ``post_load``: the constructed policy — and thus ``policy.config`` (input/image features, action
  dim, …) — is available.

Adding a check for another model is one new decorated function; the wrapper does not change. A check
MUST early-return when the checkpoint being loaded is not its concern (checks self-select on
``policy_type`` or on which artifacts the checkpoint ships), and raise ``ValueError`` on a real
mismatch.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from loguru import logger
from pipeline_configs.policy_contract import PolicyContract

from configs.lerobot import (
    LeRobotConfig,
    Modality,
    load_checkpoint_config,
    load_modality_file,
    validate_action_against_modality,
    validate_contract_against_checkpoint_config,
    validate_observation_against_modality,
)

PRE_LOAD = "pre_load"
POST_LOAD = "post_load"


@dataclass
class PreflightContext:
    """Everything a pre-flight check may inspect about one ``Load``.

    ``policy`` is ``None`` during ``pre_load`` and holds the constructed policy during ``post_load``.
    """

    policy_type: str
    checkpoint_dir: str
    config: LeRobotConfig
    contract: PolicyContract  # the loading policy's I/O contract: naming, order, and widths
    policy: Any = None


CheckFn = Callable[[PreflightContext], None]


@dataclass(frozen=True)
class _RegisteredCheck:
    """A registered check plus the policy types it applies to (``None`` = every policy)."""

    fn: CheckFn
    policy_types: frozenset[str] | None

    def applies_to(self, policy_type: str) -> bool:
        return self.policy_types is None or policy_type in self.policy_types


# Phase -> ordered checks. Registration order is run order, so a coarse check can gate a finer one.
_CHECKS: dict[str, list[_RegisteredCheck]] = {PRE_LOAD: [], POST_LOAD: []}


def preflight_check(phase: str, policy_types: Iterable[str] | None = None) -> Callable[[CheckFn], CheckFn]:
    """Decorator: register a pre-flight check to run in ``phase`` (``pre_load`` / ``post_load``).

    ``policy_types`` scopes the check to specific policies (e.g. ``("gr00t",)``); when omitted the
    check runs for every policy. A scoped check is never invoked for other policies, so it need not
    re-check ``ctx.policy_type`` itself (e.g. a modality check simply isn't registered for pi05).
    """
    if phase not in _CHECKS:
        raise ValueError(f"unknown preflight phase {phase!r}; expected one of {sorted(_CHECKS)}")
    scope = frozenset(policy_types) if policy_types is not None else None

    def register(fn: CheckFn) -> CheckFn:
        _CHECKS[phase].append(_RegisteredCheck(fn, scope))
        return fn

    return register


def run_preflight(phase: str, ctx: PreflightContext) -> None:
    """Run every check registered for ``phase`` that applies to ``ctx.policy_type``, in order.

    The first failure raises, aborting the Load; checks scoped to other policies are skipped.
    """
    for check in _CHECKS[phase]:
        if check.applies_to(ctx.policy_type):
            check.fn(ctx)


@preflight_check(PRE_LOAD)
def _spaces_match_checkpoint_config(ctx: PreflightContext) -> None:
    """Validate the loading policy's contract against the checkpoint's ``config.json`` features.

    Any LeRobot-trained checkpoint ships a ``config.json`` whose input/output features are the
    authoritative flat dims + image keys. Skipped when the checkpoint omits these features (other tooling).
    """
    ckpt = load_checkpoint_config(ctx.checkpoint_dir)
    if ckpt is None:
        logger.info(
            f"preflight: checkpoint at {ctx.checkpoint_dir!r} ships no config.json; "
            "skipping the checkpoint-config space checks"
        )
        return
    validate_contract_against_checkpoint_config(ctx.contract, ckpt)
    logger.info("preflight: observation- and action-space match checkpoint config.json")


def _resolve_gr00t_modality(ctx: PreflightContext) -> Modality | None:
    """Resolve the GR00T ``modality.json``: checkpoint-local first, then the deployment copy.

    GR00T checkpoints usually do NOT ship a ``modality.json`` (the per-field slicing is a
    deployment/embodiment artifact), so the deployment copy (``config.modality_path``) is the normal
    source. A checkpoint-local file, if one is ever present, is preferred as the more authoritative,
    self-contained record. Returns ``None`` when neither exists.
    """
    for label, path in (
        ("checkpoint-local", os.path.join(ctx.checkpoint_dir, "modality.json")),
        ("deployment", ctx.config.modality_path),
    ):
        if os.path.isfile(path):
            logger.info(f"preflight: using {label} modality.json ({path})")
            return load_modality_file(path)
    return None


@preflight_check(PRE_LOAD, policy_types=("gr00t",))
def _spaces_match_modality(ctx: PreflightContext) -> None:
    """GR00T only: both flat vectors must reproduce the checkpoint's ``modality.json`` slicing.

    The ``observation.state`` we assemble and the ``action`` we split must match, and the camera keys
    must be declared in its ``video`` block.
    """
    modality = _resolve_gr00t_modality(ctx)
    if modality is None:
        # Only GR00T checkpoints reach here; the slicing must come from somewhere.
        logger.warning(
            "preflight: GR00T checkpoint ships no modality.json and none found at the deployment "
            f"path {ctx.config.modality_path!r}; skipping the space checks (state/action may mis-slice)"
        )
        return

    # config.json image keys let the observation check flag a modality.video remap stale for these
    # weights; absent for a checkpoint trained with other tooling, which skips that arm.
    ckpt = load_checkpoint_config(ctx.checkpoint_dir)
    ckpt_image_keys = ckpt.image_feature_keys if ckpt is not None else set()

    validate_observation_against_modality(ctx.contract, modality, ckpt_image_keys)
    validate_action_against_modality(ctx.contract, modality)
    logger.info("preflight: observation- and action-space match checkpoint modality.json")

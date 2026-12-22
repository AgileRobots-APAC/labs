"""The pre-flight check registry: registration, phased dispatch, ordering, and self-selection.

Pure — exercises the plumbing in preflight.py without torch/lerobot or real weights. The individual
check *logic* (e.g. observation-vs-modality) is covered in test_modality_check.py.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from pipeline_configs.policy_contract import PolicyContract

import preflight
from configs.lerobot import LeRobotConfig
from preflight import (
    POST_LOAD,
    PRE_LOAD,
    PreflightContext,
    preflight_check,
    run_preflight,
)


@pytest.fixture(autouse=True)
def _isolate_registry() -> Iterator[dict[str, list]]:
    """Snapshot then clear the global registry, so each plumbing test exercises only the checks it
    registers itself — independent of whichever real checks the module registers at import. Yields
    the snapshot for the one test that asserts on the real registrations; restores it afterwards."""
    saved = {phase: checks[:] for phase, checks in preflight._CHECKS.items()}
    for checks in preflight._CHECKS.values():
        checks.clear()
    try:
        yield saved
    finally:
        for phase, checks in saved.items():
            preflight._CHECKS[phase] = checks


def _contract() -> PolicyContract:
    """A minimal valid contract; the plumbing tests never inspect it."""
    return PolicyContract.model_validate(
        {
            "version": 1,
            "policy": {"control_rate_hz": 20},
            "action_buffer": {"chunk_size": 16, "overlap": 8},
            "cameras": [],
            "state": [],
            "action": [
                {
                    "policy_key": "gripper",
                    "topic": "/gripper/target",
                    "message_type": "std_msgs/Float32",
                }
            ],
        }
    )


def _ctx(policy_type: str = "gr00t") -> PreflightContext:
    return PreflightContext(
        policy_type=policy_type,
        checkpoint_dir="/nope",
        config=LeRobotConfig(),
        contract=_contract(),
    )


def test_default_gr00t_check_is_registered_and_scoped(
    _isolate_registry: dict[str, list],
) -> None:
    """Importing preflight registers the space check under pre_load, scoped to gr00t only."""
    matches = [rc for rc in _isolate_registry[PRE_LOAD] if rc.fn.__name__ == "_spaces_match_modality"]
    assert len(matches) == 1
    assert matches[0].policy_types == frozenset({"gr00t"})  # never runs for pi05 etc.


def test_run_calls_registered_checks_in_order() -> None:
    """run_preflight invokes every check for the phase, in registration order."""
    calls: list[str] = []

    @preflight_check(PRE_LOAD)
    def _first(ctx: PreflightContext) -> None:
        calls.append("first")

    @preflight_check(PRE_LOAD)
    def _second(ctx: PreflightContext) -> None:
        calls.append("second")

    run_preflight(PRE_LOAD, _ctx())
    assert calls == ["first", "second"]  # order preserved; both ran


def test_phases_are_independent() -> None:
    """A post_load check never fires during pre_load and vice versa."""
    fired: list[str] = []

    @preflight_check(POST_LOAD)
    def _post(ctx: PreflightContext) -> None:
        fired.append("post")

    run_preflight(PRE_LOAD, _ctx())
    assert fired == []  # nothing post_load ran during pre_load

    run_preflight(POST_LOAD, _ctx())
    assert fired == ["post"]


def test_failure_aborts_and_skips_later_checks() -> None:
    """The first raising check aborts the phase; later checks do not run."""
    ran_after = []

    @preflight_check(PRE_LOAD)
    def _boom(ctx: PreflightContext) -> None:
        raise ValueError("bad config")

    @preflight_check(PRE_LOAD)
    def _after(ctx: PreflightContext) -> None:
        ran_after.append(True)

    with pytest.raises(ValueError, match="bad config"):
        run_preflight(PRE_LOAD, _ctx())
    assert ran_after == []


def test_scoped_check_only_runs_for_its_policy_types() -> None:
    """A check registered for specific policy_types is skipped for every other policy."""
    seen: list[str] = []

    @preflight_check(PRE_LOAD, policy_types=("pi05",))
    def _pi05_only(ctx: PreflightContext) -> None:
        seen.append(ctx.policy_type)  # no in-body policy_type guard needed

    run_preflight(PRE_LOAD, _ctx(policy_type="gr00t"))
    assert seen == []  # not invoked for gr00t

    run_preflight(PRE_LOAD, _ctx(policy_type="pi05"))
    assert seen == ["pi05"]  # invoked for pi05


def test_unscoped_check_runs_for_every_policy() -> None:
    """A check with no policy_types (the default) applies to all policies."""
    seen: list[str] = []

    @preflight_check(PRE_LOAD)
    def _all(ctx: PreflightContext) -> None:
        seen.append(ctx.policy_type)

    run_preflight(PRE_LOAD, _ctx(policy_type="gr00t"))
    run_preflight(PRE_LOAD, _ctx(policy_type="pi05"))
    assert seen == ["gr00t", "pi05"]


def _register_modality_check() -> None:
    """Re-register the real GR00T modality check into the (cleared) test registry, preserving its
    gr00t scope, so the two tests below exercise its behavior and scoping via run_preflight."""
    preflight_check(PRE_LOAD, policy_types=("gr00t",))(preflight._spaces_match_modality)


def _ctx_no_modality(policy_type: str, tmp_path: Path) -> PreflightContext:
    """A ctx whose checkpoint dir and deployment modality_path both point at nonexistent files, so
    modality resolution returns None (neither checkpoint-local nor deployment copy present)."""
    return PreflightContext(
        policy_type=policy_type,
        checkpoint_dir=str(tmp_path / "nope"),
        config=LeRobotConfig(modality_path=str(tmp_path / "nope" / "modality.json")),
        contract=_contract(),
    )


def test_gr00t_without_modality_warns_but_does_not_raise(tmp_path: Path) -> None:
    """A GR00T checkpoint with no modality.json (checkpoint-local or deployment) warns, not raises."""
    from loguru import logger

    _register_modality_check()
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        run_preflight(PRE_LOAD, _ctx_no_modality("gr00t", tmp_path))  # must not raise
    finally:
        logger.remove(sink)
    assert any("no modality.json" in m for m in messages)


def test_non_gr00t_without_modality_is_silent(tmp_path: Path) -> None:
    """pi05 is out of the modality check's scope, so a missing modality.json is silent, not warned."""
    from loguru import logger

    _register_modality_check()
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        run_preflight(PRE_LOAD, _ctx_no_modality("pi05", tmp_path))
    finally:
        logger.remove(sink)
    assert messages == []


def test_modality_resolution_prefers_checkpoint_local_then_deployment(
    tmp_path: Path,
) -> None:
    """Resolution order: a checkpoint-local modality.json wins; otherwise the deployment copy is used;
    with neither present the result is None."""
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    deployment = tmp_path / "deploy_modality.json"
    # Two distinguishable modalities: the checkpoint-local one declares a `head` video key, the
    # deployment one declares `wrist_left` — so we can tell which was loaded.
    (ckpt_dir / "modality.json").write_text('{"video": {"head": {"original_key": "x"}}}')
    deployment.write_text('{"video": {"wrist_left": {"original_key": "y"}}}')

    ctx = PreflightContext(
        policy_type="gr00t",
        checkpoint_dir=str(ckpt_dir),
        config=LeRobotConfig(modality_path=str(deployment)),
        contract=_contract(),
    )
    # Checkpoint-local present -> it wins.
    local = preflight._resolve_gr00t_modality(ctx)
    assert local is not None and set(local.video) == {"head"}

    # Remove checkpoint-local -> fall back to the deployment copy.
    (ckpt_dir / "modality.json").unlink()
    fallback = preflight._resolve_gr00t_modality(ctx)
    assert fallback is not None and set(fallback.video) == {"wrist_left"}

    # Neither present -> None.
    deployment.unlink()
    assert preflight._resolve_gr00t_modality(ctx) is None


def test_unknown_phase_is_rejected() -> None:
    """Registering into a nonexistent phase fails loud (a typo shouldn't silently never run)."""
    with pytest.raises(ValueError, match="unknown preflight phase"):

        @preflight_check("mid_load")
        def _never(ctx: PreflightContext) -> None: ...

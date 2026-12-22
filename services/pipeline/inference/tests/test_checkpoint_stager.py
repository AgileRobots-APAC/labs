"""CheckpointStager: type-aware async lifecycle, idempotency, and error surfacing.

The stager runs staging off the request thread and exposes a pollable status keyed by
``(policy_type, ref)``. The type selects a per-policy subfolder under the shared root
(``<root>/<type>/``), so the tests place checkpoints there. The real resolver runs
against a temp store (no network), exercising PENDING -> DOWNLOADING -> READY / ERROR.
"""

from __future__ import annotations

import time

from services.checkpoint_stager import CheckpointStager, StageState

_TYPE = "gr00t"


def _subdir(root, policy_type=_TYPE):
    """The per-policy subfolder the stager writes into for ``policy_type``."""
    return root / policy_type


def _wait_terminal(stager: CheckpointStager, ref: str, timeout_s: float = 2.0):
    """Poll until the (type, ref) reaches a terminal state (READY/ERROR) or the timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = stager.get_status(_TYPE, ref)
        if status is not None and status.state in (StageState.READY, StageState.ERROR):
            return status
        time.sleep(0.01)
    raise AssertionError(f"staging of {ref!r} did not finish within {timeout_s}s")


def test_local_ref_stages_to_ready_in_type_subfolder(tmp_path) -> None:
    """A local ref present in the policy's subfolder stages to READY with its relative ref."""
    (_subdir(tmp_path) / "ckpt").mkdir(parents=True)
    stager = CheckpointStager(str(tmp_path))

    stager.stage(_TYPE, "local:ckpt")
    status = _wait_terminal(stager, "local:ckpt")

    assert status.state is StageState.READY
    assert status.policy_type == _TYPE
    assert status.relative_ref == "ckpt"


def test_ref_present_only_under_other_type_is_not_found(tmp_path) -> None:
    """A ckpt under another policy's subfolder is invisible: the type picks the folder."""
    (tmp_path / "other_model" / "ckpt").mkdir(parents=True)
    stager = CheckpointStager(str(tmp_path))

    stager.stage(_TYPE, "local:ckpt")
    status = _wait_terminal(stager, "local:ckpt")

    assert status.state is StageState.ERROR


def test_missing_local_ref_stages_to_error(tmp_path) -> None:
    """A missing ref lands in ERROR with the reason, not an unhandled crash."""
    stager = CheckpointStager(str(tmp_path))

    stager.stage(_TYPE, "local:nope")
    status = _wait_terminal(stager, "local:nope")

    assert status.state is StageState.ERROR
    assert status.relative_ref is None
    assert status.message and "not found" in status.message


def test_status_none_for_unknown_ref(tmp_path) -> None:
    """Polling a (type, ref) that was never staged returns None (handler maps this to 404)."""
    assert CheckpointStager(str(tmp_path)).get_status(_TYPE, "local:never") is None


def test_same_ref_different_type_are_independent_jobs(tmp_path) -> None:
    """The same ref under two types keys two jobs writing to two subfolders."""
    (_subdir(tmp_path, "gr00t") / "ckpt").mkdir(parents=True)
    stager = CheckpointStager(str(tmp_path))

    stager.stage("gr00t", "local:ckpt")
    stager.stage("other_model", "local:ckpt")

    assert _wait_terminal(stager, "local:ckpt").state is StageState.READY  # gr00t
    other = stager.get_status("other_model", "local:ckpt")
    # other_model has no such subfolder -> its own job fails independently.
    deadline = time.monotonic() + 2.0
    while other is None or other.state not in (StageState.READY, StageState.ERROR):
        assert time.monotonic() < deadline
        time.sleep(0.01)
        other = stager.get_status("other_model", "local:ckpt")
    assert other.state is StageState.ERROR


def test_restaging_ready_ref_is_idempotent(tmp_path) -> None:
    """Re-staging a READY (type, ref) does not spawn new work; it returns the same result."""
    (_subdir(tmp_path) / "ckpt").mkdir(parents=True)
    stager = CheckpointStager(str(tmp_path))

    stager.stage(_TYPE, "local:ckpt")
    _wait_terminal(stager, "local:ckpt")
    again = stager.stage(_TYPE, "local:ckpt")

    assert again.state is StageState.READY
    assert again.relative_ref == "ckpt"


def test_failed_ref_can_be_retried(tmp_path) -> None:
    """A previously failed (type, ref) restages once its checkpoint appears in the subfolder."""
    stager = CheckpointStager(str(tmp_path))
    stager.stage(_TYPE, "local:late")
    assert _wait_terminal(stager, "local:late").state is StageState.ERROR

    (_subdir(tmp_path) / "late").mkdir(parents=True)
    stager.stage(_TYPE, "local:late")
    assert _wait_terminal(stager, "local:late").state is StageState.READY


def test_already_staged_ref_is_ready_on_the_first_call(tmp_path) -> None:
    """An on-disk ref needs no job: the first stage() call already reports READY."""
    (_subdir(tmp_path) / "ckpt").mkdir(parents=True)

    status = CheckpointStager(str(tmp_path)).stage(_TYPE, "local:ckpt")

    assert status.state is StageState.READY
    assert status.relative_ref == "ckpt"


def test_missing_ref_still_starts_a_job(tmp_path) -> None:
    """A ref not on disk goes through the async path, so its failure is reported by the job."""
    status = CheckpointStager(str(tmp_path)).stage(_TYPE, "local:nope")

    assert status.state is StageState.PENDING


def test_unextracted_archive_is_not_ready_on_the_first_call(tmp_path) -> None:
    """An archive still needs extraction, so it stays async."""
    (_subdir(tmp_path)).mkdir(parents=True)
    (_subdir(tmp_path) / "ckpt.tar").write_bytes(b"not a tar")

    status = CheckpointStager(str(tmp_path)).stage(_TYPE, "local:ckpt.tar")

    assert status.state is StageState.PENDING

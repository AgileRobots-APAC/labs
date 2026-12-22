"""Async checkpoint staging with pollable status.

Staging (resolve scheme -> download model if missing -> return a
relative ref) is intentionally decoupled from ``/inference/load`` so a
multi-GB download never blocks the control plane.

The policy type selects the **per-policy subfolder** under the shared root
(``<checkpoints_dir>/<type>/``): the downloader knows which model's folder to write
into from the declared type.

Progress is given through lifecycle state, not byte counts. This could be extended if needed.
"""

from __future__ import annotations

import enum
import os
import threading
from dataclasses import dataclass

from loguru import logger

from policies.checkpoints import resolve_checkpoint, staged_relative_ref


class StageState(enum.StrEnum):
    """Lifecycle of a staging job (stable string contract for the UI)."""

    PENDING = "PENDING"
    DOWNLOADING = "DOWNLOADING"
    READY = "READY"
    ERROR = "ERROR"


@dataclass(frozen=True)
class StageStatus:
    """A point-in-time snapshot of one staging job.

    ``relative_ref`` is set only on READY and is exactly the value to pass to
    ``/inference/load``. ``message`` carries the failure reason on ERROR.
    """

    policy_type: str
    ref: str
    state: StageState
    relative_ref: str | None = None
    message: str | None = None


class CheckpointStager:
    """Owns background staging jobs, one per ``(policy_type, ref)``, idempotent re-staging."""

    def __init__(self, checkpoints_dir: str) -> None:
        """Bind the stager to its shared checkpoints root."""
        self._checkpoints_dir = checkpoints_dir  # shared root; per-policy subfolder is joined per job
        self._lock = threading.Lock()
        self._jobs: dict[tuple[str, str], StageStatus] = {}

    def stage(self, policy_type: str, ref: str) -> StageStatus:
        """Start staging ``ref`` for ``policy_type`` if not already in flight/done; return status.

        Idempotent: a PENDING/DOWNLOADING/READY job is returned as-is (no duplicate
        download). A previously failed job is retried. A ref already on disk returns READY
        at once, so the caller can load without a poll round-trip.
        """
        key = (policy_type, ref)
        ready = self._already_staged(policy_type, ref)
        if ready is not None:
            self._set_status(ready)  # replaces a stale ERROR so get_status agrees
            return ready
        with self._lock:
            existing = self._jobs.get(key)
            if existing is not None and existing.state is not StageState.ERROR:
                return existing
            status = StageStatus(policy_type=policy_type, ref=ref, state=StageState.PENDING)
            self._jobs[key] = status
        name = f"stage:{policy_type}:{ref}"
        threading.Thread(target=self._run, args=(policy_type, ref), daemon=True, name=name).start()
        return status

    def get_status(self, policy_type: str, ref: str) -> StageStatus | None:
        """Return the latest status for ``(policy_type, ref)``, or None if never staged."""
        with self._lock:
            existing = self._jobs.get((policy_type, ref))
        if existing is not None:
            return existing

        # Look for durable ``.stage_complete`` marker in case the in-memory job is gone
        staging_root = os.path.join(self._checkpoints_dir, policy_type)
        relative_ref = staged_relative_ref(ref, staging_root)
        if relative_ref is None:
            return None
        return StageStatus(
            policy_type=policy_type,
            ref=ref,
            state=StageState.READY,
            relative_ref=relative_ref,
        )

    def _already_staged(self, policy_type: str, ref: str) -> StageStatus | None:
        staging_root = os.path.join(self._checkpoints_dir, policy_type)
        try:
            relative_ref = staged_relative_ref(ref, staging_root)
        except Exception:  # a malformed ref surfaces as ERROR from the job, as before
            return None
        if relative_ref is None:
            return None
        return StageStatus(policy_type=policy_type, ref=ref, state=StageState.READY, relative_ref=relative_ref)

    def _run(self, policy_type: str, ref: str) -> None:
        self._set_status(StageStatus(policy_type=policy_type, ref=ref, state=StageState.DOWNLOADING))
        # The type names the per-policy subfolder; the sidecar mounts exactly this path, so the
        # ref the resolver returns (relative to it) resolves identically on both sides.
        staging_root = os.path.join(self._checkpoints_dir, policy_type)
        try:
            relative_ref = resolve_checkpoint(ref, staging_root)
        except Exception as e:
            logger.exception(f"Staging {ref!r} for {policy_type!r} failed: {e}")
            self._set_status(
                StageStatus(
                    policy_type=policy_type,
                    ref=ref,
                    state=StageState.ERROR,
                    message=str(e),
                )
            )
            return
        logger.info(f"Staged checkpoint {ref!r} for {policy_type!r} -> {relative_ref!r}")
        self._set_status(
            StageStatus(
                policy_type=policy_type,
                ref=ref,
                state=StageState.READY,
                relative_ref=relative_ref,
            )
        )

    def _set_status(self, status: StageStatus) -> None:
        with self._lock:
            self._jobs[(status.policy_type, status.ref)] = status

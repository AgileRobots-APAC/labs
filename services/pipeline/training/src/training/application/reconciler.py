from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime

from training.application.errors import StaleJobRecord
from training.application.ports import (
    ArtifactStore,
    CallRunner,
    JobRepository,
    PublicationScheduler,
    ReconciliationObserver,
    TrainingBackend,
)
from training.domain.lifecycle import TERMINAL_STATES, transition
from training.domain.models import BackendJobState, JobRecord, JobState


class Reconciler:
    def __init__(
        self,
        repository: JobRepository,
        backends: Mapping[str, TrainingBackend],
        calls: CallRunner,
        observer: ReconciliationObserver,
        now: Callable[[], datetime],
        publications: PublicationScheduler,
        artifacts: Mapping[str, ArtifactStore] | None = None,
        runnable_timeout_seconds: int | None = None,
    ) -> None:
        self._repository = repository
        self._backends = backends
        self._calls = calls
        self._observer = observer
        self._now = now
        self._publications = publications
        self._artifacts = artifacts
        self._runnable_timeout_seconds = runnable_timeout_seconds

    def run_once(self) -> None:
        for record in self._repository.list():
            if record.state is JobState.PUBLISHING:
                # the backend job is done; publication runs off the loop so ticks keep polling other jobs
                self._publications.schedule(record.spec.job_id)
            elif record.state not in TERMINAL_STATES:
                self._run_job(record)

    def _run_job(self, record: JobRecord) -> None:
        try:
            self._reconcile(record)
        except StaleJobRecord:
            # An operator or a submit moved the job on mid-tick; the next tick starts from what they wrote
            return
        except TimeoutError as error:
            self._observer.timed_out(record.spec.job_id, record.spec.backend, str(error))
        except Exception as error:
            # one job's transient backend error (e.g. AWS connectivity) must not stop reconciliation for the rest
            self._observer.reconcile_failed(record.spec.job_id, record.spec.backend, str(error))

    def _reconcile(self, record: JobRecord) -> None:
        backend = self._backends[record.spec.backend]
        if record.handle is None:
            handle = self._calls.call(backend.find_by_job_id, record.spec.job_id)
            if record.state is JobState.CANCELLING:
                self._settle_cancel_without_handle(backend, record, handle)
                return
            if handle is None:
                return
            record = transition(record, JobState.SUBMITTED, handle=handle, updated_at=self._now())
            self._repository.save(record, expected=JobState.PENDING)

        timeout_seconds = self._runnable_timeout_seconds
        if timeout_seconds is not None and self._queued_past_timeout(record, timeout_seconds):
            self._cancel_queued_job(backend, record, f"exceeded runnable timeout of {timeout_seconds}s while queued")
            self._observer.runnable_timeout_exceeded(record.spec.job_id, record.spec.backend, timeout_seconds)
            return

        backend_state = self._calls.call(backend.poll, record.handle)
        if backend_state.unplaceable and record.state is JobState.SUBMITTED:
            reason = backend_state.reason or "no reason given"
            self._cancel_queued_job(backend, record, f"the backend can never place it: {reason}")
            self._observer.unplaceable_cancelled(record.spec.job_id, record.spec.backend, reason)
            return
        overrun_cap = self._overrun_cap(backend, record, backend_state)
        if overrun_cap is not None:
            self._stop_overrun_job(backend, record, overrun_cap)
            return
        updated = self._apply_backend_state(record, backend_state)
        if updated != record:
            self._repository.save(updated, expected=record.state)
        if updated.state is JobState.PUBLISHING:
            self._publications.schedule(updated.spec.job_id)

    def _settle_cancel_without_handle(self, backend: TrainingBackend, record: JobRecord, handle: str | None) -> None:
        if handle is None:
            # A submit still in flight loses its save to this and stops the job it creates
            cancelled = transition(record, JobState.CANCELLED, updated_at=self._now())
            self._repository.save(cancelled, expected=JobState.CANCELLING)
            return
        self._calls.call(backend.cancel, handle, record.reason or "cancelled")
        adopted = record.model_copy(update={"handle": handle, "updated_at": self._now()})
        self._repository.save(adopted, expected=JobState.CANCELLING)

    def _queued_past_timeout(self, record: JobRecord, timeout_seconds: int) -> bool:
        # started_at is None means the job has never reached RUNNING, i.e. it is stuck queued
        # (AWS Batch RUNNABLE or a retry storm bouncing SUBMITTED<->RUNNABLE), not merely restarting
        if record.state is not JobState.SUBMITTED or record.started_at is not None:
            return False
        elapsed = (self._now() - record.created_at).total_seconds()
        return elapsed >= timeout_seconds

    def _overrun_cap(self, backend: TrainingBackend, record: JobRecord, polled: BackendJobState) -> int | None:
        # Smoke only: older records carry a full-run cap that was never enforced
        cap = record.spec.runtime_timeout_seconds if record.spec.smoke else None
        if cap is None or backend.enforces_runtime_timeout or polled.state is not JobState.RUNNING:
            return None
        if record.state is not JobState.RUNNING or record.started_at is None:
            return None
        return cap if (self._now() - record.started_at).total_seconds() >= cap else None

    def _stop_overrun_job(self, backend: TrainingBackend, record: JobRecord, timeout_seconds: int) -> None:
        reason = f"exceeded runtime cap of {timeout_seconds}s"
        self._calls.call(backend.cancel, record.handle, reason)
        # FAILED, like a job AWS Batch stops at its attempt duration
        failed = transition(record, JobState.FAILED, reason=reason, updated_at=self._now())
        self._repository.save(failed, expected=record.state)
        self._observer.runtime_timeout_exceeded(record.spec.job_id, record.spec.backend, timeout_seconds)

    def _cancel_queued_job(self, backend: TrainingBackend, record: JobRecord, why: str) -> None:
        reason = f"cancelled: {why}"
        self._calls.call(backend.cancel, record.handle, reason)
        cancelling = transition(record, JobState.CANCELLING, reason=reason, updated_at=self._now())
        self._repository.save(cancelling, expected=record.state)

    def _apply_backend_state(self, record: JobRecord, backend: BackendJobState) -> JobRecord:
        now = self._now()
        cancelling = record.state is JobState.CANCELLING
        # A cancel's reason outlives what the backend reports while stopping the job
        reason = record.reason if cancelling else backend.reason
        common = {"reason": reason, "progress": backend.progress, "updated_at": now}
        if backend.state is JobState.SUBMITTED:
            return record.model_copy(update=common)
        if backend.state is JobState.RUNNING:
            if record.state is JobState.SUBMITTED:
                return transition(record, JobState.RUNNING, started_at=record.started_at or now, **common)
            return record.model_copy(update=common)
        if cancelling and backend.state in (JobState.SUCCEEDED, JobState.FAILED):
            # A stopped job reports failed; one that finished before the cancel landed stays cancelled, unpublished
            return transition(record, JobState.CANCELLED, **common)
        if backend.state is JobState.SUCCEEDED:
            return self._succeed(record, common)
        if backend.state is JobState.FAILED:
            return transition(record, JobState.FAILED, **(common | {"reason": self._failure_reason(record, backend)}))
        if backend.state is JobState.CANCELLED:
            return transition(record, JobState.CANCELLED, **common)
        return record.model_copy(update=common)

    def _artifact_store(self, record: JobRecord) -> ArtifactStore | None:
        return self._artifacts.get(record.spec.backend) if self._artifacts is not None else None

    def _failure_reason(self, record: JobRecord, backend: BackendJobState) -> str | None:
        artifacts = self._artifact_store(record)
        recorded = artifacts.failure_reason(record.spec) if artifacts is not None else None
        return recorded or backend.reason

    def _succeed(self, record: JobRecord, updates: Mapping[str, object]) -> JobRecord:
        artifacts = self._artifact_store(record)
        if artifacts is not None and not artifacts.run_complete(record.spec):
            return transition(
                record,
                JobState.UNKNOWN,
                **(dict(updates) | {"reason": "backend exited successfully without .run_complete"}),
            )
        if record.state is JobState.SUBMITTED:
            record = transition(record, JobState.RUNNING, started_at=record.started_at or self._now(), **updates)
        return transition(record, JobState.PUBLISHING, **updates)

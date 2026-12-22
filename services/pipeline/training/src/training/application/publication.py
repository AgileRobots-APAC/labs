from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime

from training.application.checkpoint_manifest import checkpoint_manifest
from training.application.ports import ArtifactStore, JobRepository
from training.application.progress import latest_progress, progress_events
from training.domain.lifecycle import transition
from training.domain.models import JobRecord, JobState, Progress

_GB = 1e9
_MB = 1e6


# Not a TimeoutError: that is an OSError, which shutil.copytree collects instead of raising
class PublicationDeadlineExceeded(Exception):
    pass


@dataclass(frozen=True)
class PublicationLimits:
    min_bytes_per_second: float
    slack_seconds: float
    heartbeat_seconds: float = 5.0


class Publisher:
    def __init__(
        self,
        repository: JobRepository,
        artifacts: Mapping[str, ArtifactStore],
        now: Callable[[], datetime],
        clock: Callable[[], float],
        limits: PublicationLimits,
    ) -> None:
        self._repository = repository
        self._artifacts = artifacts
        self._now = now
        self._clock = clock
        self._limits = limits

    def publish(self, job_id: str) -> None:
        # Re-read: a worker scheduled from a stale tick may find the job already finished
        record = self._repository.get(job_id)
        if record.state is not JobState.PUBLISHING:
            return
        self._repository.save(self._publish(record), expected=JobState.PUBLISHING)

    def _publish(self, record: JobRecord) -> JobRecord:
        artifacts = self._artifacts.get(record.spec.backend)
        if artifacts is None:
            return self._failed(record, f"no artifact store configured for backend {record.spec.backend!r}")
        try:
            # A re-entered publication (restart, retry) re-reads a record whose progress holds heartbeat byte counts
            trained = latest_progress(progress_events(artifacts.progress_lines(record.spec)))
            record = record.model_copy(update={"progress": trained})
            return self._copy_latest_checkpoint(record, artifacts)
        except Exception as error:
            return self._failed(record, str(error))

    def _copy_latest_checkpoint(self, record: JobRecord, artifacts: ArtifactStore) -> JobRecord:
        checkpoints = artifacts.committed_checkpoints(record.spec)
        if not checkpoints:
            raise FileNotFoundError("run completed without a committed checkpoint")
        latest = max(checkpoints, key=lambda item: item.step)
        manifest = checkpoint_manifest(record, latest.step, artifacts.checkpoint_files(record.spec, latest))
        tracker = _PublicationTracker(record, latest.step, self._repository, self._now, self._clock, self._limits)
        output = artifacts.publish_checkpoint(record.spec, latest, manifest, tracker)
        if output.uri != record.spec.output.uri:
            raise ValueError(f"artifact publisher returned {output.uri!r}, expected {record.spec.output.uri!r}")
        return transition(record, JobState.SUCCEEDED, output=output, updated_at=self._now())

    def _failed(self, record: JobRecord, reason: str) -> JobRecord:
        return transition(record, JobState.PUBLISH_FAILED, reason=reason, updated_at=self._now())


class _PublicationTracker:
    def __init__(
        self,
        record: JobRecord,
        step: int,
        repository: JobRepository,
        now: Callable[[], datetime],
        clock: Callable[[], float],
        limits: PublicationLimits,
    ) -> None:
        self._record = record
        self._step = step
        self._repository = repository
        self._now = now
        self._clock = clock
        self._limits = limits
        self._started_at = clock()
        self._deadline_seconds: float | None = None
        self._total_bytes = 0
        self._copied_bytes = 0
        self._last_heartbeat = self._started_at

    def started(self, total_bytes: int) -> None:
        self._total_bytes = total_bytes
        self._deadline_seconds = total_bytes / self._limits.min_bytes_per_second + self._limits.slack_seconds
        self._heartbeat()

    def transferred(self, byte_count: int) -> None:
        self._copied_bytes += byte_count
        if self._clock() - self._last_heartbeat >= self._limits.heartbeat_seconds:
            self._heartbeat()

    def object_copied(self) -> None:
        elapsed = self._clock() - self._started_at
        if self._deadline_seconds is not None and elapsed > self._deadline_seconds:
            raise PublicationDeadlineExceeded(
                f"publication exceeded its {self._deadline_seconds:.0f}s deadline: "
                f"{self._copied_bytes / _GB:.1f}/{self._total_bytes / _GB:.1f} GB copied in {elapsed:.0f}s, "
                f"minimum {self._limits.min_bytes_per_second / _MB:g} MB/s plus {self._limits.slack_seconds:.0f}s"
            )

    def _heartbeat(self) -> None:
        self._last_heartbeat = self._clock()
        message = f"publishing checkpoint {self._step}: {self._copied_bytes / _GB:.1f}/{self._total_bytes / _GB:.1f} GB"
        progress = Progress(current=self._copied_bytes, total=self._total_bytes, message=message)
        self._record = self._record.model_copy(update={"progress": progress, "updated_at": self._now()})
        self._repository.save(self._record, expected=JobState.PUBLISHING)

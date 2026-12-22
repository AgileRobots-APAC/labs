from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

from training.application.ports import JobRepository
from training.domain.lifecycle import TERMINAL_STATES
from training.domain.models import JobRecord, JobState


class CredentialStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ok: bool
    # static, assume-role, sso, instance-role, none, unresolved, or botocore's method name for anything else
    source: str
    needs_human: bool = False
    expires_at: datetime | None = None
    error: str | None = None
    checked_at: datetime


class CredentialProbe(Protocol):
    def probe(self) -> CredentialStatus: ...


class StaleJob(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str
    state: JobState
    updated_at: datetime
    lag_seconds: int


class HealthReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["healthy", "degraded"]
    reasons: tuple[str, ...]
    # None when no AWS backend is configured, so there is nothing to probe
    credentials: CredentialStatus | None
    stale_jobs: tuple[StaleJob, ...] = ()


class ServiceHealth:
    def __init__(
        self,
        repository: JobRepository,
        credentials: CredentialProbe | None,
        now: Callable[[], datetime],
        stale_after: timedelta,
    ) -> None:
        self._repository = repository
        self._credentials = credentials
        self._now = now
        self._stale_after = stale_after

    def report(self) -> HealthReport:
        credentials = self._credentials.probe() if self._credentials is not None else None
        now = self._now()
        stale_records = [record for record in self._repository.list() if self._is_stale_at(record, now)]
        reasons: list[str] = []
        if credentials is not None and not credentials.ok:
            reasons.append(f"AWS credentials failed: {credentials.error}")
        # without a handle the backend never accepted the job, so only a person can cancel or resubmit it
        stalled = [record.spec.job_id for record in stale_records if record.handle is not None]
        if stalled:
            reasons.append(f"reconciliation stalled for {', '.join(stalled)}")
        return HealthReport(
            status="degraded" if reasons else "healthy",
            reasons=tuple(reasons),
            credentials=credentials,
            stale_jobs=tuple(_stale_job(record, now) for record in stale_records),
        )

    def is_stale(self, record: JobRecord) -> bool:
        return self._is_stale_at(record, self._now())

    def _is_stale_at(self, record: JobRecord, now: datetime) -> bool:
        # every successful tick or publication heartbeat refreshes updated_at, so lag means nothing reconciles it
        return record.state not in TERMINAL_STATES and now - _last_update(record) > self._stale_after


def _stale_job(record: JobRecord, now: datetime) -> StaleJob:
    updated_at = _last_update(record)
    return StaleJob(
        job_id=record.spec.job_id,
        state=record.state,
        updated_at=updated_at,
        lag_seconds=int((now - updated_at).total_seconds()),
    )


def _last_update(record: JobRecord) -> datetime:
    return record.updated_at or record.created_at

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from lerobot_fixture import HYPERPARAMS

from training.adapters.json_repository import JsonJobRepository
from training.application.doctor import service_doctor_report
from training.application.health import CredentialStatus, HealthReport, ServiceHealth, StaleJob
from training.domain.models import JobRecord, JobState

NOW = datetime(2026, 9, 23, 12, tzinfo=UTC)


def record(job_id: str, state: JobState, updated_at: datetime | None, handle: str | None = None) -> JobRecord:
    return JobRecord.model_validate(
        {
            "spec": {
                "job_id": job_id,
                "recipe_id": "gr00t",
                "backend": "local",
                "dataset": {"type": "stored", "uri": "local:test-dataset", "manifest_digest": "sha256:" + "d" * 64},
                "policy_interface_digest": "sha256:" + "e" * 64,
                "output": {"uri": "local:output"},
                "hyperparams": HYPERPARAMS,
                "contract": {"content": {}, "digest": "sha256:contract"},
                "image_digest": "sha256:image",
                "trainer_version": "lerobot==0.7.0",
            },
            "state": state,
            "owner": "operator",
            "rendered_argv": ["lerobot-train"],
            "service_sha": "test-sha",
            "created_at": NOW - timedelta(days=1),
            "updated_at": updated_at,
            "handle": handle,
        }
    )


class StaticProbe:
    def __init__(self, status: CredentialStatus) -> None:
        self.status = status

    def probe(self) -> CredentialStatus:
        return self.status


def credentials(**updates: object) -> CredentialStatus:
    return CredentialStatus.model_validate({"ok": True, "source": "assume-role", "checked_at": NOW} | updates)


def make_health(tmp_path, probe: StaticProbe | None = None, records: tuple[JobRecord, ...] = ()) -> ServiceHealth:
    repository = JsonJobRepository(tmp_path)
    for item in records:
        repository.create(item)
    return ServiceHealth(repository, probe, lambda: NOW, stale_after=timedelta(seconds=150))


def test_failing_credentials_degrade_health_and_name_the_cause(tmp_path) -> None:
    expired = credentials(ok=False, source="static", error="Credentials were refreshed, but are still expired")

    report = make_health(tmp_path, StaticProbe(expired)).report()

    assert report.status == "degraded"
    assert report.reasons == ("AWS credentials failed: Credentials were refreshed, but are still expired",)
    assert report.credentials == expired


def test_working_credentials_and_no_aws_backend_are_healthy(tmp_path) -> None:
    assert make_health(tmp_path, StaticProbe(credentials())).report().status == "healthy"
    assert make_health(tmp_path, None).report() == HealthReport(status="healthy", reasons=(), credentials=None)


def test_only_non_terminal_records_lagging_past_the_threshold_are_stale(tmp_path) -> None:
    lagging = record("job-lagging", JobState.RUNNING, NOW - timedelta(hours=3))
    never_updated = record("job-never-updated", JobState.PENDING, None)
    recent = record("job-recent", JobState.RUNNING, NOW - timedelta(seconds=150))
    finished = record("job-finished", JobState.SUCCEEDED, NOW - timedelta(days=1))
    health = make_health(tmp_path, records=(lagging, never_updated, recent, finished))

    report = health.report()

    assert set(report.stale_jobs) == {
        StaleJob(job_id="job-lagging", state=JobState.RUNNING, updated_at=lagging.updated_at, lag_seconds=10800),
        StaleJob(
            job_id="job-never-updated", state=JobState.PENDING, updated_at=never_updated.created_at, lag_seconds=86400
        ),
    }
    assert [health.is_stale(item) for item in (lagging, never_updated, recent, finished)] == [True, True, False, False]


def test_a_stale_job_the_backend_knows_degrades_health_and_names_it(tmp_path) -> None:
    lagging = record("job-lagging", JobState.RUNNING, NOW - timedelta(hours=3), handle="batch-1")

    report = make_health(tmp_path, StaticProbe(credentials()), records=(lagging,)).report()

    assert report.status == "degraded"
    assert report.reasons == ("reconciliation stalled for job-lagging",)


def test_an_orphaned_pending_job_is_listed_stale_without_degrading_health(tmp_path) -> None:
    orphan = record("job-orphan", JobState.PENDING, NOW - timedelta(hours=3))

    report = make_health(tmp_path, StaticProbe(credentials()), records=(orphan,)).report()

    assert report.status == "healthy"
    assert [job.job_id for job in report.stale_jobs] == ["job-orphan"]


def test_service_doctor_reports_source_expiry_and_stale_records() -> None:
    report = HealthReport(
        status="degraded",
        reasons=("AWS credentials failed: token expired",),
        credentials=credentials(
            ok=False,
            source="assume-role",
            needs_human=True,
            expires_at=datetime(2026, 9, 23, 9, tzinfo=UTC),
            error="token expired",
        ),
        stale_jobs=(
            StaleJob(job_id="job-1", state=JobState.RUNNING, updated_at=NOW - timedelta(hours=3), lag_seconds=10800),
        ),
    )

    checks = {check.name: check for check in service_doctor_report(report).checks}

    assert checks["aws_credentials"].status == "FAIL"
    assert checks["aws_credentials"].evidence == (
        "source=assume-role",
        "expires_at=2026-09-23T09:00:00+00:00",
        "refresh needs a human (SSO or MFA source)",
        "error=token expired",
    )
    assert checks["stale_jobs"].status == "WARN"
    assert checks["stale_jobs"].evidence == ("job-1 RUNNING: no update for 10800s since 2026-09-23T09:00:00+00:00",)


def test_service_doctor_warns_on_interactive_sources_and_passes_without_aws() -> None:
    interactive = HealthReport(status="healthy", reasons=(), credentials=credentials(source="sso", needs_human=True))
    without_aws = HealthReport(status="healthy", reasons=(), credentials=None)

    interactive_checks = {check.name: check for check in service_doctor_report(interactive).checks}
    without_aws_checks = {check.name: check for check in service_doctor_report(without_aws).checks}

    assert interactive_checks["aws_credentials"].status == "WARN"
    assert interactive_checks["aws_credentials"].evidence[1] == "expires_at=unknown"
    assert without_aws_checks["aws_credentials"].status == "PASS"
    assert without_aws_checks["aws_credentials"].evidence == ("not probed: AWS Batch is not configured",)
    assert (without_aws_checks["stale_jobs"].status, without_aws_checks["stale_jobs"].evidence) == (
        "PASS",
        ("none observed",),
    )

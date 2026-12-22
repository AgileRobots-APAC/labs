from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

from training.application.health import CredentialStatus, HealthReport, StaleJob


class ProbeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ok: bool
    evidence: tuple[str, ...] = ()
    has_findings: bool | None = None


class RootProbe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    exists: bool
    readable: bool
    writable: bool


class DoctorCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    status: Literal["PASS", "WARN", "FAIL"]
    evidence: tuple[str, ...]


class DoctorReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # The station footer applies to the local probes only
    advisory_only: bool = True
    checks: tuple[DoctorCheck, ...]


class LocalDoctorEnvironment(Protocol):
    def docker_access(self) -> ProbeResult: ...

    def gpu_consumers(self) -> ProbeResult: ...

    def training_containers(self) -> ProbeResult: ...

    def host_memory_mib(self) -> int | None: ...

    def root(self, path: str) -> RootProbe: ...


class LocalDoctor:
    def __init__(
        self,
        environment: LocalDoctorEnvironment,
        datasets_root: str,
        artifacts_root: str,
        host_reserve_gb: int | None = None,
    ) -> None:
        self._environment = environment
        self._datasets_root = datasets_root
        self._artifacts_root = artifacts_root
        # None skips the check: only the service knows the configured backends.local.host_reserve_gb
        self._host_reserve_gb = host_reserve_gb

    def run(self) -> DoctorReport:
        docker = self._environment.docker_access()
        consumers = self._environment.gpu_consumers()
        containers = self._environment.training_containers()
        datasets = self._environment.root(self._datasets_root)
        artifacts = self._environment.root(self._artifacts_root)
        checks: tuple[DoctorCheck, ...] = (
            self._availability("docker_access", docker),
            self._absence("gpu_consumers", consumers),
            self._absence("training_containers", containers),
            self._root("datasets_root", datasets, require_write=False),
            self._root("artifacts_root", artifacts, require_write=True),
        )
        if self._host_reserve_gb is not None:
            checks += (self._memory_limit(self._host_reserve_gb, self._environment.host_memory_mib()),)
        return DoctorReport(checks=checks)

    @staticmethod
    def _memory_limit(reserve_gb: int, host_mib: int | None) -> DoctorCheck:
        setting = f"backends.local.host_reserve_gb={reserve_gb}"
        if host_mib is None:
            evidence = (setting, "host memory unknown, so local jobs are refused")
            return DoctorCheck(name="memory_limit", status="FAIL", evidence=evidence)
        host_gib = host_mib / 1024
        if reserve_gb * 1024 >= host_mib:
            advice = (
                f"host has {host_gib:.1f} GiB, so local jobs are refused: "
                "lower backends.local.host_reserve_gb in config_training.yml"
            )
            return DoctorCheck(name="memory_limit", status="FAIL", evidence=(setting, advice))
        usable = f"host has {host_gib:.1f} GiB, so local jobs together may use up to {host_gib - reserve_gb:.1f} GiB"
        evidence = (setting, usable)
        return DoctorCheck(name="memory_limit", status="PASS", evidence=evidence)

    @staticmethod
    def _availability(name: str, probe: ProbeResult) -> DoctorCheck:
        return DoctorCheck(name=name, status="PASS" if probe.ok else "FAIL", evidence=probe.evidence)

    @staticmethod
    def _absence(name: str, probe: ProbeResult) -> DoctorCheck:
        has_findings = probe.has_findings if probe.has_findings is not None else bool(probe.evidence)
        status: Literal["PASS", "WARN", "FAIL"] = "FAIL" if not probe.ok else "WARN" if has_findings else "PASS"
        evidence = probe.evidence or ("none observed",)
        return DoctorCheck(name=name, status=status, evidence=evidence)

    @staticmethod
    def _root(name: str, probe: RootProbe, *, require_write: bool) -> DoctorCheck:
        usable = probe.exists and probe.readable and (probe.writable or not require_write)
        evidence = (
            f"path={probe.path}",
            f"exists={str(probe.exists).lower()}",
            f"readable={str(probe.readable).lower()}",
            f"writable={str(probe.writable).lower()}",
        )
        return DoctorCheck(name=name, status="PASS" if usable else "FAIL", evidence=evidence)


def service_doctor_report(health: HealthReport) -> DoctorReport:
    return DoctorReport(
        advisory_only=False,
        checks=(_credentials_check(health.credentials), _stale_jobs_check(health.stale_jobs)),
    )


def _credentials_check(credentials: CredentialStatus | None) -> DoctorCheck:
    if credentials is None:
        return DoctorCheck(name="aws_credentials", status="PASS", evidence=("not probed: AWS Batch is not configured",))
    evidence = [
        f"source={credentials.source}",
        f"expires_at={credentials.expires_at.isoformat() if credentials.expires_at else 'unknown'}",
    ]
    if credentials.needs_human:
        evidence.append("refresh needs a human (SSO or MFA source)")
    if credentials.error:
        evidence.append(f"error={credentials.error}")
    status: Literal["PASS", "WARN", "FAIL"] = (
        "FAIL" if not credentials.ok else "WARN" if credentials.needs_human else "PASS"
    )
    return DoctorCheck(name="aws_credentials", status=status, evidence=tuple(evidence))


def _stale_jobs_check(stale_jobs: tuple[StaleJob, ...]) -> DoctorCheck:
    evidence = tuple(
        f"{job.job_id} {job.state}: no update for {job.lag_seconds}s since {job.updated_at.isoformat()}"
        for job in stale_jobs
    )
    return DoctorCheck(
        name="stale_jobs", status="WARN" if evidence else "PASS", evidence=evidence or ("none observed",)
    )

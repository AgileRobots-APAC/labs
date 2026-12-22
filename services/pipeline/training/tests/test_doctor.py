from dataclasses import dataclass

from training.application.doctor import DoctorCheck, LocalDoctor, ProbeResult, RootProbe


@dataclass
class FakeLocalDoctorEnvironment:
    docker: ProbeResult
    consumers: ProbeResult
    containers: ProbeResult
    roots: dict[str, RootProbe]
    memory_mib: int | None = None

    def docker_access(self) -> ProbeResult:
        return self.docker

    def gpu_consumers(self) -> ProbeResult:
        return self.consumers

    def training_containers(self) -> ProbeResult:
        return self.containers

    def host_memory_mib(self) -> int | None:
        return self.memory_mib

    def root(self, path: str) -> RootProbe:
        return self.roots[path]


def test_local_doctor_reports_evidence_without_claiming_reservation(tmp_path) -> None:
    datasets = tmp_path / "datasets"
    artifacts = tmp_path / "checkpoints"
    environment = FakeLocalDoctorEnvironment(
        docker=ProbeResult(ok=True, evidence=("Docker 28.3.3",)),
        consumers=ProbeResult(ok=True, evidence=("GPU 0: python pid=42 memory=2048 MiB",)),
        containers=ProbeResult(ok=True, evidence=("job-abc running",)),
        roots={
            str(datasets): RootProbe(path=str(datasets), exists=True, readable=True, writable=False),
            str(artifacts): RootProbe(path=str(artifacts), exists=True, readable=True, writable=True),
        },
    )

    report = LocalDoctor(environment, str(datasets), str(artifacts)).run()

    assert report.advisory_only is True
    assert [(check.name, check.status) for check in report.checks] == [
        ("docker_access", "PASS"),
        ("gpu_consumers", "WARN"),
        ("training_containers", "WARN"),
        ("datasets_root", "PASS"),
        ("artifacts_root", "PASS"),
    ]
    assert report.checks[1].evidence == ("GPU 0: python pid=42 memory=2048 MiB",)


def test_local_doctor_fails_unavailable_docker_and_invalid_roots(tmp_path) -> None:
    datasets = tmp_path / "datasets"
    artifacts = tmp_path / "checkpoints"
    environment = FakeLocalDoctorEnvironment(
        docker=ProbeResult(ok=False, evidence=("permission denied",)),
        consumers=ProbeResult(ok=False, evidence=("nvidia-smi unavailable",)),
        containers=ProbeResult(ok=False, evidence=("Docker unavailable",)),
        roots={
            str(datasets): RootProbe(path=str(datasets), exists=False, readable=False, writable=False),
            str(artifacts): RootProbe(path=str(artifacts), exists=True, readable=True, writable=False),
        },
    )

    report = LocalDoctor(environment, str(datasets), str(artifacts)).run()

    assert [check.status for check in report.checks] == ["FAIL", "FAIL", "FAIL", "FAIL", "FAIL"]


def test_local_doctor_reports_gpu_capacity_without_warning_when_no_consumers(tmp_path) -> None:
    root = RootProbe(path=str(tmp_path), exists=True, readable=True, writable=True)
    environment = FakeLocalDoctorEnvironment(
        docker=ProbeResult(ok=True),
        consumers=ProbeResult(
            ok=True,
            evidence=("GPU 0: 24.0/24.0 GiB free; no processes >=2 GiB",),
            has_findings=False,
        ),
        containers=ProbeResult(ok=True),
        roots={str(tmp_path): root},
    )

    report = LocalDoctor(environment, str(tmp_path), str(tmp_path)).run()

    assert report.checks[1].status == "PASS"
    assert report.checks[1].evidence == ("GPU 0: 24.0/24.0 GiB free; no processes >=2 GiB",)


def _memory_limit(tmp_path, reserve_gb: int | None, host_mib: int | None) -> DoctorCheck | None:
    root = RootProbe(path=str(tmp_path), exists=True, readable=True, writable=True)
    environment = FakeLocalDoctorEnvironment(
        docker=ProbeResult(ok=True),
        consumers=ProbeResult(ok=True),
        containers=ProbeResult(ok=True),
        roots={str(tmp_path): root},
        memory_mib=host_mib,
    )
    checks = LocalDoctor(environment, str(tmp_path), str(tmp_path), reserve_gb).run().checks
    return next((check for check in checks if check.name == "memory_limit"), None)


def test_local_doctor_reports_the_memory_jobs_may_use(tmp_path) -> None:
    check = _memory_limit(tmp_path, 16, 126452)

    assert check is not None
    assert check.status == "PASS"
    assert check.evidence == (
        "backends.local.host_reserve_gb=16",
        "host has 123.5 GiB, so local jobs together may use up to 107.5 GiB",
    )


def test_local_doctor_fails_a_reserve_that_leaves_jobs_no_memory(tmp_path) -> None:
    check = _memory_limit(tmp_path, 16, 16 * 1024)

    assert check is not None
    assert check.status == "FAIL"
    assert check.evidence[1] == (
        "host has 16.0 GiB, so local jobs are refused: lower backends.local.host_reserve_gb in config_training.yml"
    )


def test_local_doctor_fails_unknown_host_memory_and_skips_without_a_reserve(tmp_path) -> None:
    unknown = _memory_limit(tmp_path, 16, None)

    assert unknown is not None
    assert unknown.status == "FAIL"
    assert unknown.evidence[1] == "host memory unknown, so local jobs are refused"
    assert _memory_limit(tmp_path, None, 126452) is None

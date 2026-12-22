from dataclasses import dataclass, field

from training.adapters.commands import CommandResult
from training.adapters.local_doctor import LocalDoctorHost


@dataclass
class FakeCommandRunner:
    results: list[CommandResult]
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def run(self, argv: list[str]) -> CommandResult:
        self.calls.append(tuple(argv))
        return self.results.pop(0)


def test_local_doctor_host_uses_read_only_evidence_commands() -> None:
    runner = FakeCommandRunner(
        [
            CommandResult(0, "28.3.3\n", ""),
            CommandResult(0, "0, GPU-abc, 22016, 24576\n1, GPU-def, 24576, 24576\n", ""),
            CommandResult(
                0,
                "GPU-abc, 42, python, 2048\nGPU-def, 43, /isaac-sim/kit/kit, 721\n",
                "",
            ),
            CommandResult(0, "job-abc\tUp 2 minutes\n", ""),
        ]
    )
    host = LocalDoctorHost(runner)

    docker = host.docker_access()
    consumers = host.gpu_consumers()
    containers = host.training_containers()

    assert docker.evidence == ("28.3.3",)
    assert consumers.has_findings is True
    assert consumers.evidence == (
        "GPU 0: 21.5/24.0 GiB free; PID 42, process=python, memory=2.0 GiB",
        "GPU 1: 24.0/24.0 GiB free; no processes >=2 GiB",
    )
    assert containers.evidence == ("job-abc\tUp 2 minutes",)
    assert runner.calls == [
        ("docker", "version", "--format", "{{.Server.Version}}"),
        (
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ),
        (
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ),
        ("docker", "ps", "--filter", "label=labs.training.job_id", "--format", "{{.Names}}\t{{.Status}}"),
    ]


def test_local_doctor_host_preserves_probe_failure_evidence() -> None:
    runner = FakeCommandRunner([CommandResult(1, "", "permission denied\n")])

    result = LocalDoctorHost(runner).docker_access()

    assert result.ok is False
    assert result.evidence == ("permission denied",)


def _gpu_consumers(stdout: str, gpu_device_ids: tuple[str, ...] | None) -> tuple[bool, tuple[str, ...]]:
    runner = FakeCommandRunner(
        [CommandResult(0, "0, GPU-abc, 20000, 24576\n1, GPU-def, 20000, 24576\n", ""), CommandResult(0, stdout, "")]
    )
    result = LocalDoctorHost(runner, gpu_device_ids).gpu_consumers()
    assert result.ok is True
    return result.has_findings, result.evidence


def test_a_consumer_on_a_gpu_training_does_not_use_is_reported_but_not_a_finding() -> None:
    has_findings, evidence = _gpu_consumers("GPU-def, 7, ZED_Depth, 3072\n", ("0",))

    assert has_findings is False
    assert evidence[1] == "GPU 1 (not used for training): 19.5/24.0 GiB free; PID 7, process=ZED_Depth, memory=3.0 GiB"


def test_training_gpus_match_by_uuid_as_docker_device_ids_allow() -> None:
    has_findings, _ = _gpu_consumers("GPU-def, 7, python, 3072\n", ("GPU-def",))

    assert has_findings is True


def test_a_consumer_whose_memory_nvidia_smi_cannot_read_counts_as_a_finding() -> None:
    has_findings, evidence = _gpu_consumers("GPU-abc, 9, python, [N/A]\n", None)

    assert has_findings is True
    assert evidence[0].endswith("PID 9, process=python, memory=unknown")


def test_host_memory_reads_memtotal_in_mib(tmp_path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       129487660 kB\nMemFree:         8000000 kB\n")

    assert LocalDoctorHost(FakeCommandRunner([]), meminfo=meminfo).host_memory_mib() == 126452


def test_host_memory_is_unknown_without_a_readable_memtotal(tmp_path) -> None:
    garbled = tmp_path / "meminfo"
    garbled.write_text("MemFree: 8000000 kB\n")

    assert LocalDoctorHost(FakeCommandRunner([]), meminfo=garbled).host_memory_mib() is None
    assert LocalDoctorHost(FakeCommandRunner([]), meminfo=tmp_path / "missing").host_memory_mib() is None

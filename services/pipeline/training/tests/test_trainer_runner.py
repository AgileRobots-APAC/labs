from __future__ import annotations

from dataclasses import dataclass, field

from training.trainer.runner import RunMeasurements, run_training


class FakeProcess:
    stdout = object()

    def __init__(self, events: list[str]) -> None:
        self._events = events
        self._polls = iter([None, None, 0])

    def poll(self) -> int | None:
        self._events.append("poll")
        return next(self._polls)

    def wait(self) -> int:
        self._events.append("wait-process")
        return 0


@dataclass
class FakeArtifacts:
    events: list[str]
    finalized: list[tuple[int, RunMeasurements]] = field(default_factory=list)

    def resume_arguments(self) -> list[str]:
        self.events.append("resume")
        return ["--resume=true", "--config_path=checkpoint/config.json"]

    def stage_available(self) -> None:
        self.events.append("stage")

    def finalize(self, exit_code: int, measurements: RunMeasurements) -> None:
        self.events.append("finalize")
        self.finalized.append((exit_code, measurements))


class FakeOutputCapture:
    def __init__(self, events: list[str]) -> None:
        self._events = events

    def join(self) -> None:
        self._events.append("join-output")


def test_run_policy_coordinates_environment_ports_and_records_peak_shm_gpu_and_container_memory() -> None:
    events: list[str] = []
    artifacts = FakeArtifacts(events)
    launched: list[list[str]] = []
    shm_samples = iter([10, 30, 20, 40])
    gpu_samples = iter([(100, 100), (900, 300), None, (500, 700)])

    def start_process(argv: list[str]) -> FakeProcess:
        events.append("launch")
        launched.append(argv)
        return FakeProcess(events)

    def start_output_capture(stream: object | None) -> FakeOutputCapture:
        assert stream is FakeProcess.stdout
        events.append("capture-output")
        return FakeOutputCapture(events)

    exit_code = run_training(
        ["lerobot-train", "--steps=20"],
        artifacts=artifacts,
        start_process=start_process,
        start_output_capture=start_output_capture,
        sample_shm_used_bytes=lambda: next(shm_samples),
        sample_gpu_memory_used_mib=lambda: next(gpu_samples),
        read_peak_container_memory_bytes=lambda: events.append("read-peak-memory") or 5000,
        wait_for_next_poll=lambda: events.append("wait-poll"),
        gpu_count=4,
        batch_size=2,
    )

    assert exit_code == 0
    assert launched == [
        [
            "lerobot-train",
            "--steps=20",
            "--resume=true",
            "--config_path=checkpoint/config.json",
        ]
    ]

    assert events == [
        "resume",
        "launch",
        "capture-output",
        "poll",
        "stage",
        "wait-poll",
        "poll",
        "stage",
        "wait-poll",
        "poll",
        "wait-process",
        "join-output",
        "read-peak-memory",
        "finalize",
    ]
    assert artifacts.finalized == [
        (
            0,
            RunMeasurements(
                peak_shm_used_bytes=40,
                peak_gpu_memory_used_mib=(900, 700),
                peak_container_memory_bytes=5000,
                gpu_count=4,
                batch_size_per_gpu=2,
            ),
        )
    ]

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from training.trainer.gpu_memory import GpuMemorySample, peak_per_gpu


class TrainerProcess(Protocol):
    @property
    def stdout(self) -> object | None: ...

    def poll(self) -> int | None: ...

    def wait(self) -> int: ...


class OutputCapture(Protocol):
    def join(self) -> None: ...


@dataclass(frozen=True)
class RunMeasurements:
    peak_shm_used_bytes: int
    peak_gpu_memory_used_mib: GpuMemorySample | None
    peak_container_memory_bytes: int | None
    gpu_count: int
    batch_size_per_gpu: int | None

    @property
    def effective_batch_size(self) -> int | None:
        if self.batch_size_per_gpu is None:
            return None
        return self.batch_size_per_gpu * self.gpu_count


class RunArtifacts(Protocol):
    def resume_arguments(self) -> list[str]: ...

    def stage_available(self) -> None: ...

    def finalize(self, exit_code: int, measurements: RunMeasurements) -> None: ...


def run_training(
    argv: list[str],
    *,
    artifacts: RunArtifacts,
    start_process: Callable[[list[str]], TrainerProcess],
    start_output_capture: Callable[[object | None], OutputCapture],
    sample_shm_used_bytes: Callable[[], int],
    sample_gpu_memory_used_mib: Callable[[], GpuMemorySample | None],
    read_peak_container_memory_bytes: Callable[[], int | None],
    wait_for_next_poll: Callable[[], None],
    gpu_count: int = 1,
    batch_size: int | None = None,
) -> int:
    process = start_process([*argv, *artifacts.resume_arguments()])
    output_capture = start_output_capture(process.stdout)
    peak_shm_used_bytes = 0
    peak_gpu_memory_used_mib: GpuMemorySample | None = None

    def sample_peaks() -> None:
        nonlocal peak_shm_used_bytes, peak_gpu_memory_used_mib
        peak_shm_used_bytes = max(peak_shm_used_bytes, sample_shm_used_bytes())
        peak_gpu_memory_used_mib = peak_per_gpu(peak_gpu_memory_used_mib, sample_gpu_memory_used_mib())

    sample_peaks()
    while process.poll() is None:
        artifacts.stage_available()
        sample_peaks()
        wait_for_next_poll()
    exit_code = process.wait()
    output_capture.join()
    sample_peaks()
    artifacts.finalize(
        exit_code,
        RunMeasurements(
            peak_shm_used_bytes=peak_shm_used_bytes,
            peak_gpu_memory_used_mib=peak_gpu_memory_used_mib,
            peak_container_memory_bytes=read_peak_container_memory_bytes(),
            gpu_count=gpu_count,
            batch_size_per_gpu=batch_size,
        ),
    )
    return exit_code

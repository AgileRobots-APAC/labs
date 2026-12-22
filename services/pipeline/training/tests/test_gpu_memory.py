from __future__ import annotations

import subprocess

import pytest

from training.trainer.gpu_memory import parse_memory_used_mib, peak_per_gpu
from training.trainer.runtime import nvidia_smi_memory_used_mib

NVIDIA_SMI = ["nvidia-smi"]


def test_parses_one_value_per_gpu_in_index_order() -> None:
    assert parse_memory_used_mib("66800\n1024\n") == (66800, 1024)


@pytest.mark.parametrize("output", ["", "\n", "[N/A]\n", "66800\n[N/A]\n", "No devices were found\n"])
def test_unreadable_output_is_no_sample(output: str) -> None:
    assert parse_memory_used_mib(output) is None


def test_peak_keeps_each_gpus_own_maximum() -> None:
    assert peak_per_gpu((10, 50), (30, 20)) == (30, 50)


def test_a_missing_sample_keeps_the_previous_peak() -> None:
    assert peak_per_gpu((10, 50), None) == (10, 50)
    assert peak_per_gpu(None, (30, 20)) == (30, 20)
    assert peak_per_gpu(None, None) is None


def test_a_sample_with_another_gpu_count_is_ignored_rather_than_misattributed() -> None:
    assert peak_per_gpu((10, 50), (30,)) == (10, 50)


def test_sampler_queries_bare_per_gpu_memory_used_with_a_timeout() -> None:
    calls: list[tuple[list[str], float]] = []

    def run(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        calls.append((argv, timeout))
        return subprocess.CompletedProcess(argv, 0, stdout="512\n")

    assert nvidia_smi_memory_used_mib(run=run, timeout_seconds=5.0) == (512,)
    [(argv, timeout)] = calls
    assert argv[0] == "nvidia-smi"
    assert {"--query-gpu=memory.used", "--format=csv,noheader,nounits"} <= set(argv)
    assert timeout == 5.0


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError("nvidia-smi"),
        subprocess.TimeoutExpired(NVIDIA_SMI, 5.0),
        subprocess.CalledProcessError(9, NVIDIA_SMI),
    ],
)
def test_sampler_reports_no_sample_when_nvidia_smi_fails(failure: Exception) -> None:
    def run(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        raise failure

    assert nvidia_smi_memory_used_mib(run=run, timeout_seconds=5.0) is None

from __future__ import annotations

import pytest

from training.application.errors import PreflightError
from training.application.resources import MemoryHold, ResourceLimits, Shape, host_limits
from training.domain.models import ComputeResources, JobState, ResourceRequest

TABLE = ResourceLimits(
    defaults={1: Shape(vcpu=16, memory_mib=120000), 4: Shape(vcpu=46, memory_mib=360000)},
)
HOST = ResourceLimits(
    defaults={count: Shape(vcpu=32, memory_mib=110000) for count in (1, 2)},
    maximum=Shape(vcpu=32, memory_mib=110000),
)


def test_absent_vcpu_and_memory_take_the_gpu_counts_default() -> None:
    resolved = TABLE.resolve(ResourceRequest(gpu_count=4))

    assert resolved == ComputeResources(gpu_count=4, vcpu=46, memory_mib=360000)


def test_an_explicit_value_overrides_only_its_own_default() -> None:
    resolved = TABLE.resolve(ResourceRequest(gpu_count=1, memory_mib=200000))

    assert resolved == ComputeResources(gpu_count=1, vcpu=16, memory_mib=200000)


def test_a_gpu_count_without_a_default_is_refused_naming_the_supported_counts() -> None:
    with pytest.raises(PreflightError, match=r"gpu_count 2 .* supports 1, 4"):
        TABLE.resolve(ResourceRequest(gpu_count=2))


@pytest.mark.parametrize("request_", [ResourceRequest(vcpu=33), ResourceRequest(memory_mib=110001)])
def test_a_value_above_the_maximum_is_refused(request_: ResourceRequest) -> None:
    with pytest.raises(PreflightError, match="exceeds"):
        HOST.resolve(request_)


def test_without_a_maximum_any_explicit_value_passes() -> None:
    resolved = TABLE.resolve(ResourceRequest(gpu_count=1, vcpu=999, memory_mib=9_999_999))

    assert (resolved.vcpu, resolved.memory_mib) == (999, 9_999_999)


def test_a_hosts_limits_leave_its_reserve_and_default_every_gpu_count_to_the_rest() -> None:
    limits = host_limits(memory_mib=128 * 1024, vcpu=24, reserve_mib=16 * 1024, gpu_counts=(1, 2))

    assert limits.maximum == Shape(vcpu=24, memory_mib=112 * 1024)
    assert limits.defaults == {1: limits.maximum, 2: limits.maximum}


@pytest.mark.parametrize("memory_mib", [16 * 1024, None])
def test_a_host_with_no_memory_beyond_its_reserve_offers_no_gpu_count(memory_mib: int | None) -> None:
    limits = host_limits(memory_mib=memory_mib, vcpu=8, reserve_mib=16 * 1024, gpu_counts=(1,))

    with pytest.raises(PreflightError, match="offers no resources: see the doctor's memory_limit check"):
        limits.resolve(ResourceRequest())


def test_memory_held_by_active_jobs_counts_against_the_maximum() -> None:
    held = (MemoryHold("job-a", JobState.RUNNING, 40000), MemoryHold("job-b", JobState.PENDING, 20000))

    with pytest.raises(PreflightError, match="memory_mib 60000 exceeds the 50000 MiB left: active jobs hold 60000"):
        HOST.resolve(ResourceRequest(memory_mib=60000), held)


def test_a_refusal_names_each_holding_job_so_the_operator_knows_what_to_cancel() -> None:
    held = (MemoryHold("job-a", JobState.RUNNING, 40000), MemoryHold("job-b", JobState.PENDING, 20000))

    with pytest.raises(PreflightError, match=r": job-a RUNNING 40000, job-b PENDING 20000$"):
        HOST.resolve(ResourceRequest(memory_mib=60000), held)


def test_a_job_that_fits_beside_the_held_memory_passes() -> None:
    resolved = HOST.resolve(ResourceRequest(memory_mib=50000), (MemoryHold("job-a", JobState.RUNNING, 60000),))

    assert resolved.memory_mib == 50000


def test_without_a_maximum_held_memory_refuses_nothing() -> None:
    resolved = TABLE.resolve(ResourceRequest(gpu_count=1), (MemoryHold("job-a", JobState.RUNNING, 10_000_000),))

    assert resolved.memory_mib == 120000

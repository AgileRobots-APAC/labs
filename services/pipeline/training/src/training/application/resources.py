"""Resolves a job's vCPU and memory from its GPU count, per backend."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from training.application.errors import PreflightError
from training.domain.models import ComputeResources, JobState, ResourceRequest


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Shape(_Frozen):
    vcpu: int = Field(ge=1)
    memory_mib: int = Field(ge=1)


@dataclass(frozen=True)
class MemoryHold:
    job_id: str
    state: JobState
    memory_mib: int


class ResourceLimits(_Frozen):
    defaults: Mapping[int, Shape]  # keyed by the GPU counts the backend accepts
    maximum: Shape | None = None  # None: the backend reports an unplaceable job instead

    def resolve(self, request: ResourceRequest, held: Sequence[MemoryHold] = ()) -> ComputeResources:
        if not self.defaults:
            raise PreflightError("this backend offers no resources: see the doctor's memory_limit check")
        default = self.defaults.get(request.gpu_count)
        if default is None:
            supported = ", ".join(str(count) for count in sorted(self.defaults))
            raise PreflightError(f"gpu_count {request.gpu_count} is not offered: this backend supports {supported}")
        vcpu = request.vcpu or default.vcpu
        memory_mib = request.memory_mib or default.memory_mib
        if self.maximum is not None:
            _refuse_above("vcpu", vcpu, self.maximum.vcpu)
            _refuse_overcommit(memory_mib, held, self.maximum.memory_mib)
        return ComputeResources(gpu_count=request.gpu_count, vcpu=vcpu, memory_mib=memory_mib)


def host_limits(*, memory_mib: int | None, vcpu: int, reserve_mib: int, gpu_counts: tuple[int, ...]) -> ResourceLimits:
    """Caps a station's jobs at its RAM minus the reserve; every GPU count defaults to the cap."""
    available_mib = memory_mib - reserve_mib if memory_mib is not None else 0
    if available_mib <= 0:
        return ResourceLimits(defaults={})
    maximum = Shape(vcpu=vcpu, memory_mib=available_mib)
    return ResourceLimits(defaults=dict.fromkeys(gpu_counts, maximum), maximum=maximum)


def _refuse_above(name: str, value: int, maximum: int) -> None:
    if value > maximum:
        raise PreflightError(f"{name} {value} exceeds this backend's maximum of {maximum}")


def _refuse_overcommit(memory_mib: int, held: Sequence[MemoryHold], maximum_mib: int) -> None:
    held_mib = sum(hold.memory_mib for hold in held)
    left_mib = maximum_mib - held_mib
    if memory_mib > left_mib:
        holders = ", ".join(f"{hold.job_id} {hold.state} {hold.memory_mib}" for hold in held)
        raise PreflightError(
            f"memory_mib {memory_mib} exceeds the {left_mib} MiB left: active jobs hold {held_mib} "
            f"of this backend's maximum of {maximum_mib}: {holders}"
        )

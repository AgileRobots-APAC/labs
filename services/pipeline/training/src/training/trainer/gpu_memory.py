from __future__ import annotations

GpuMemorySample = tuple[int, ...]


def parse_memory_used_mib(output: str) -> GpuMemorySample | None:
    values = output.split()
    if not values or not all(value.isdigit() for value in values):
        return None
    return tuple(int(value) for value in values)


def peak_per_gpu(peak: GpuMemorySample | None, sample: GpuMemorySample | None) -> GpuMemorySample | None:
    if sample is None:
        return peak
    if peak is None:
        return sample
    # A lost GPU fails the trainer itself; raising here would orphan it and skip finalize
    if len(peak) != len(sample):
        return peak
    return tuple(max(before, now) for before, now in zip(peak, sample, strict=True))

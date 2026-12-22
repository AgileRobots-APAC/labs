"""What a client needs to compose a submission: enabled backends, presets, datasets and the station check"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from training.application.doctor import DoctorReport
from training.application.errors import DatasetSourceUnavailable
from training.application.resources import ResourceLimits
from training.application.submission import RuntimeLimits
from training.domain.models import CompactSubmitJob


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BackendInfo(_Frozen):
    name: str
    image: str | None  # used when a compact request omits image_digest
    output_root: str  # a bare output name is appended to this ref
    runtime: RuntimeLimits
    progress_refresh_seconds: float  # how often a client polling job progress can see something new
    resources: ResourceLimits
    queue: str | None = None  # AWS Batch queue, whose compute environment picks the instance


# The one preset-file key that is not part of the request, so it never reaches a submission
RECOMMENDED_INSTANCE = "recommended_instance"


class Preset(_Frozen):
    name: str
    backend: str
    gpu_memory_gb: int  # per GPU on the hardware the preset is sized for, so batch_size reads against it
    recommended_instance: str | None = None  # AWS presets only: the queue still picks the instance
    request: CompactSubmitJob


class DatasetEntry(_Frozen):
    uri: str
    backends: tuple[str, ...]
    codebase_version: str | None = None
    episodes: int | None = None
    manifest_digest: str | None = None  # None: training refuses it until task dataset-import gives it one
    producer: str | None = None  # the manifest's writer, so an import is never mistaken for builder output
    problem: str | None = None  # why its metadata could not be read


class DatasetCatalog(_Frozen):
    datasets: tuple[DatasetEntry, ...]
    unavailable: tuple[str, ...] = ()  # sources that could not be listed, so their datasets are missing


class DatasetLister(Protocol):
    def entries(self) -> list[DatasetEntry]: ...


class TrainingCatalog:
    def __init__(
        self,
        backends: Sequence[BackendInfo],
        presets: Sequence[Preset],
        dataset_sources: Sequence[DatasetLister],
        station: Callable[[], DoctorReport],
    ) -> None:
        self._backends = tuple(backends)
        self._presets = tuple(presets)
        self._dataset_sources = tuple(dataset_sources)
        self._station = station

    def backends(self) -> tuple[BackendInfo, ...]:
        return self._backends

    def presets(self) -> tuple[Preset, ...]:
        return self._presets

    def datasets(self) -> DatasetCatalog:
        entries: list[DatasetEntry] = []
        unavailable: list[str] = []
        for source in self._dataset_sources:
            try:
                entries.extend(source.entries())
            except DatasetSourceUnavailable as error:
                unavailable.append(str(error))
        return DatasetCatalog(datasets=tuple(entries), unavailable=tuple(unavailable))

    def station(self) -> DoctorReport:
        return self._station()

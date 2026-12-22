from __future__ import annotations

from collections.abc import Mapping

from pipeline_artifacts.dataset_structure import DatasetInventory
from pipeline_artifacts.refs import parse_ref

from training.application.errors import PreflightError
from training.application.ports import (
    DatasetInventoryReader,
    DatasetManifestReader,
    DatasetStatsReader,
    ManifestedDataset,
)


class RoutedDatasetInventory:
    def __init__(self, readers: Mapping[str, DatasetInventoryReader]) -> None:
        self._readers = readers

    def read(self, dataset_uri: str) -> DatasetInventory:
        return _reader(self._readers, dataset_uri).read(dataset_uri)


class RoutedDatasetManifests:
    def __init__(self, readers: Mapping[str, DatasetManifestReader]) -> None:
        self._readers = readers

    def read(self, dataset_uri: str) -> ManifestedDataset:
        return _reader(self._readers, dataset_uri).read(dataset_uri)


class RoutedDatasetStats:
    def __init__(self, readers: Mapping[str, DatasetStatsReader]) -> None:
        self._readers = readers

    def has_quantile_stats(self, dataset_uri: str) -> bool:
        return _reader(self._readers, dataset_uri).has_quantile_stats(dataset_uri)


def _reader[Reader](readers: Mapping[str, Reader], dataset_uri: str) -> Reader:
    scheme = parse_ref(dataset_uri).scheme
    try:
        return readers[scheme]
    except KeyError:
        raise PreflightError(f"cannot inspect dataset {dataset_uri}: no reader for scheme {scheme}") from None

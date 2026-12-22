from __future__ import annotations

import json
from pathlib import Path

from pipeline_artifacts.dataset_reader import INFO, DatasetStructureError, read_local_dataset_inventory
from pipeline_artifacts.dataset_structure import DatasetInventory
from pipeline_artifacts.manifest import MANIFEST_FILENAME

from training.adapters.dataset_stats import has_genuine_quantile_stats
from training.adapters.lerobot_metadata import dataset_entry
from training.adapters.local_paths import parse_local_uri
from training.application.catalog import DatasetEntry
from training.application.dataset_manifest import verified_dataset
from training.application.errors import DatasetSourceUnavailable, PreflightError
from training.application.ports import ManifestedDataset


class LocalDatasetStats:
    def __init__(self, datasets_root: Path) -> None:
        self._datasets_root = datasets_root

    def has_quantile_stats(self, dataset_uri: str) -> bool:
        try:
            relative = parse_local_uri(dataset_uri)
        except ValueError:
            return False
        path = self._datasets_root / relative / "meta" / "stats.json"
        try:
            content = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        return has_genuine_quantile_stats(content)


class LocalDatasetManifests:
    def __init__(self, datasets_root: Path) -> None:
        self._datasets_root = datasets_root

    def read(self, dataset_uri: str) -> ManifestedDataset:
        try:
            dataset = self._datasets_root / parse_local_uri(dataset_uri)
        except ValueError as error:
            raise PreflightError(f"cannot inspect dataset {dataset_uri!r}") from error
        if not dataset.is_dir():
            raise PreflightError(f"dataset {dataset_uri} not found under {self._datasets_root}")
        sizes = {
            path.relative_to(dataset).as_posix(): path.stat().st_size for path in dataset.rglob("*") if path.is_file()
        }
        return verified_dataset(dataset_uri, _read_optional(dataset / MANIFEST_FILENAME), sizes)


class LocalDatasetLister:
    # Batch rejects local: refs
    _BACKENDS = ("local",)

    def __init__(self, datasets_root: Path) -> None:
        self._datasets_root = datasets_root

    def entries(self) -> list[DatasetEntry]:
        try:
            # Dot-directories are builder and import staging (`.<name>.tmp`)
            children = sorted(path for path in self._datasets_root.iterdir() if path.is_dir() and path.name[0] != ".")
        except OSError as error:
            raise DatasetSourceUnavailable(f"cannot list {self._datasets_root}: {error}") from error
        return [self._entry(child) for child in children]

    def _entry(self, dataset: Path) -> DatasetEntry:
        uri = f"local:{dataset.name}"
        try:
            info = _read_optional(dataset / INFO)
            manifest = _read_optional(dataset / MANIFEST_FILENAME)
        except OSError as error:
            return DatasetEntry(uri=uri, backends=self._BACKENDS, problem=str(error))
        return dataset_entry(uri, self._BACKENDS, info, manifest)


class LocalDatasetInventory:
    def __init__(self, datasets_root: Path) -> None:
        self._datasets_root = datasets_root

    def read(self, dataset_uri: str) -> DatasetInventory:
        try:
            dataset = self._datasets_root / parse_local_uri(dataset_uri)
        except ValueError as error:
            raise PreflightError(f"cannot inspect dataset {dataset_uri!r}") from error
        try:
            return read_local_dataset_inventory(dataset)
        except DatasetStructureError as error:
            raise PreflightError(str(error)) from error


def _read_optional(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None

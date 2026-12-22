"""Decodes a lerobot v3.0 dataset's meta files into a `DatasetInventory`."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from pipeline_artifacts.dataset_structure import (
    CONTENT_DIRECTORIES,
    DatasetInventory,
    EpisodeMeta,
    FileLocation,
    FrameRange,
    TimeSpan,
)

INFO = "meta/info.json"
STATS = "meta/stats.json"
EPISODES_DIRECTORY = "meta/episodes"
_REQUIRED_COLUMNS = ("episode_index", "tasks", "length")


class DatasetStructureError(Exception):
    """A dataset's metadata could not be decoded into a `DatasetInventory`."""


def read_episodes(parquet_files: Iterable[bytes]) -> tuple[EpisodeMeta, ...]:
    """Decodes lerobot v3.0 `meta/episodes/*/*.parquet` rows into index order, skipping the per-episode stats."""
    episodes = [_episode(row) for content in parquet_files for row in _rows(content)]
    return tuple(sorted(episodes, key=lambda episode: episode.index))


def read_json(content: bytes | None, name: str) -> dict[str, Any] | None:
    if content is None:
        return None
    try:
        return dict(json.loads(content))
    except (json.JSONDecodeError, TypeError, ValueError) as error:
        raise DatasetStructureError(f"{name}: not a JSON object: {error}") from error


def read_local_dataset_inventory(dataset_dir: Path) -> DatasetInventory:
    """Reads a lerobot v3.0 dataset's structural metadata from a directory on disk."""
    episode_files = sorted((dataset_dir / EPISODES_DIRECTORY).glob("*/*.parquet"))
    if not episode_files:
        raise DatasetStructureError(
            f"dataset {dataset_dir} has no episode metadata under {dataset_dir / EPISODES_DIRECTORY}"
        )
    return DatasetInventory(
        episodes=read_episodes(path.read_bytes() for path in episode_files),
        info=read_json(_read_optional(dataset_dir / INFO), INFO),
        stats=read_json(_read_optional(dataset_dir / STATS), STATS),
        files={
            path.relative_to(dataset_dir).as_posix(): path.stat().st_size
            for directory in CONTENT_DIRECTORIES
            for path in (dataset_dir / directory).rglob("*")
            if path.is_file()
        },
    )


def read_local_frame_ranges(data_file: Path) -> dict[int, FrameRange]:
    """Each episode's [start, end) in the global `index` column of a lerobot v3.0 data parquet file."""
    frames = pq.read_table(data_file, columns=["episode_index", "index"])
    spans = frames.group_by("episode_index").aggregate([("index", "min"), ("index", "max")])
    return {row["episode_index"]: (row["index_min"], row["index_max"] + 1) for row in spans.to_pylist()}


def _rows(content: bytes) -> list[dict[str, Any]]:
    parquet = pq.ParquetFile(pa.BufferReader(content))
    names = parquet.schema_arrow.names
    missing = [column for column in _REQUIRED_COLUMNS if column not in names]
    if missing:
        raise DatasetStructureError(f"{EPISODES_DIRECTORY}: missing columns {missing}")
    columns = [name for name in names if not name.startswith("stats/")]
    return list(parquet.read(columns=columns).to_pylist())


def _episode(row: Mapping[str, Any]) -> EpisodeMeta:
    video_keys = {name.split("/")[1] for name in row if name.startswith("videos/") and name.endswith("/chunk_index")}
    return EpisodeMeta(
        index=row["episode_index"],
        task=(row["tasks"] or [""])[0],
        length=row["length"],
        data_file=_location(row, "data"),
        video_files={key: location for key in video_keys if (location := _location(row, f"videos/{key}")) is not None},
        video_spans={key: span for key in video_keys if (span := _time_span(row, f"videos/{key}")) is not None},
        frame_range=_frame_range(row),
    )


def _location(row: Mapping[str, Any], prefix: str) -> FileLocation | None:
    chunk_index, file_index = row.get(f"{prefix}/chunk_index"), row.get(f"{prefix}/file_index")
    if chunk_index is None or file_index is None:
        return None
    return int(chunk_index), int(file_index)


def _time_span(row: Mapping[str, Any], prefix: str) -> TimeSpan | None:
    start, end = row.get(f"{prefix}/from_timestamp"), row.get(f"{prefix}/to_timestamp")
    if start is None or end is None:
        return None
    return float(start), float(end)


def _frame_range(row: Mapping[str, Any]) -> FrameRange | None:
    start, end = row.get("dataset_from_index"), row.get("dataset_to_index")
    if start is None or end is None:
        return None
    return int(start), int(end)


def _read_optional(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None

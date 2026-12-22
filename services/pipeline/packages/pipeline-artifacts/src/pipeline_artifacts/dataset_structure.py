"""Structural checks over a lerobot v3.0 dataset's decoded metadata, kept IO-free so policy layers can import it"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

_CONTRACT_VECTORS = {"state": "observation.state", "action": "action"}
_VISUAL_DTYPES = frozenset({"video", "image"})
_STAT_KEYS = ("mean", "std", "min", "max", "q01", "q99")
# Where lerobot reads episode payload from; meta/ is decoded separately
CONTENT_DIRECTORIES = ("data", "videos")

# (chunk_index, file_index) of the file an episode lives in
FileLocation = tuple[int, int]
# [start, end) of an episode's frames in the dataset-wide `index` column
FrameRange = tuple[int, int]
# [from, to) seconds of an episode's frames within the video file it shares with other episodes
TimeSpan = tuple[float, float]


@dataclass(frozen=True)
class EpisodeMeta:
    index: int
    # lerobot groups by an episode's first task when it holds out an eval split (datasets/factory.py)
    task: str
    length: int
    data_file: FileLocation | None = None
    video_files: Mapping[str, FileLocation] = field(default_factory=dict)
    # video key -> where in its video file the episode sits
    video_spans: Mapping[str, TimeSpan] = field(default_factory=dict)
    # what meta/episodes declares; lerobot clamps frame lookups to it
    frame_range: FrameRange | None = None


@dataclass(frozen=True)
class DatasetInventory:
    """What a structural check knows about a dataset without downloading its data or video files."""

    episodes: tuple[EpisodeMeta, ...]
    info: Mapping[str, Any] | None = None
    stats: Mapping[str, Any] | None = None
    # dataset-relative path -> size in bytes
    files: Mapping[str, int] = field(default_factory=dict)


def episodes_by_task(episodes: Iterable[EpisodeMeta]) -> dict[str, list[EpisodeMeta]]:
    grouped: dict[str, list[EpisodeMeta]] = {}
    for episode in sorted(episodes, key=lambda item: item.index):
        grouped.setdefault(episode.task, []).append(episode)
    return grouped


def dataset_violations(inventory: DatasetInventory, contract: Mapping[str, Any], *, codebase_version: str) -> list[str]:
    violations: list[str] = []
    if inventory.info is None:
        violations.append("meta/info.json: missing")
    else:
        violations += _version_violations(inventory.info, codebase_version)
        violations += _count_violations(inventory)
        violations += _file_violations(inventory)
        violations += _contract_violations(inventory.info.get("features", {}), contract)
        violations += _resolution_violations(inventory.info.get("features", {}))
    violations += _stats_violations(inventory.stats)
    return violations


def _version_violations(info: Mapping[str, Any], expected: str) -> list[str]:
    actual = info.get("codebase_version")
    if actual == expected:
        return []
    # training never converts its input, and lerobot's converter rewrites the dataset in place
    return [
        f"codebase_version: expected {expected}, got {actual}; convert a copy with lerobot's convert_dataset_v21_to_v30"
    ]


def _count_violations(inventory: DatasetInventory) -> list[str]:
    info = inventory.info or {}
    violations = []
    episodes = len(inventory.episodes)
    if info.get("total_episodes") != episodes:
        violations.append(f"total_episodes: expected {info.get('total_episodes')}, got {episodes}")
    frames = sum(episode.length for episode in inventory.episodes)
    if info.get("total_frames") != frames:
        violations.append(f"total_frames: expected {info.get('total_frames')}, got {frames}")
    indices = [episode.index for episode in inventory.episodes]
    unexpected = [index for position, index in enumerate(sorted(indices)) if index != position]
    if unexpected:
        violations.append(
            f"episode_index: expected contiguous 0..{episodes - 1}, got gaps or duplicates at {unexpected[:10]}"
        )
    return violations


def _file_violations(inventory: DatasetInventory) -> list[str]:
    info = inventory.info or {}
    video_keys = [key for key, feature in info.get("features", {}).items() if feature.get("dtype") == "video"]
    templates = ("data_path", "video_path") if video_keys else ("data_path",)
    missing = [f"{template}: missing from meta/info.json" for template in templates if template not in info]
    if missing:
        return missing
    references: dict[str, list[int]] = {}
    unreferenced: dict[str, list[int]] = {}
    for episode in inventory.episodes:
        locations = [("data", episode.data_file)] + [(key, episode.video_files.get(key)) for key in video_keys]
        for name, location in locations:
            if location is None:
                unreferenced.setdefault(name, []).append(episode.index)
            else:
                references.setdefault(_file_path(info, name, location), []).append(episode.index)
    violations = [f"{name}: no file reference in {_episodes(indices)}" for name, indices in unreferenced.items()]
    for path, indices in sorted(references.items()):
        size = inventory.files.get(path)
        if not size:
            state = "missing" if size is None else "empty"
            violations.append(f"{path}: {state}, referenced by {_episodes(indices)}")
    return violations


def _episodes(indices: list[int]) -> str:
    return f"1 episode ({indices[0]})" if len(indices) == 1 else f"{len(indices)} episodes (first {min(indices)})"


def data_file_path(info: Mapping[str, Any], location: FileLocation) -> str:
    """The dataset-relative path of the data file at `location`, per info.json's `data_path` template."""
    chunk_index, file_index = location
    return str(info["data_path"]).format(chunk_index=chunk_index, file_index=file_index)


def video_file_path(info: Mapping[str, Any], video_key: str, location: FileLocation) -> str:
    """The dataset-relative path of `video_key`'s video file at `location`, per info.json's `video_path` template."""
    chunk_index, file_index = location
    return str(info["video_path"]).format(video_key=video_key, chunk_index=chunk_index, file_index=file_index)


def _file_path(info: Mapping[str, Any], name: str, location: FileLocation) -> str:
    return data_file_path(info, location) if name == "data" else video_file_path(info, name, location)


def _contract_violations(features: Mapping[str, Any], contract: Mapping[str, Any]) -> list[str]:
    violations = []
    for section, feature_key in _CONTRACT_VECTORS.items():
        width = (features.get(feature_key, {}).get("shape") or [0])[0]
        for group, bounds in contract.get(section, {}).items():
            start, end = bounds.get("start", 0), bounds.get("end", 0)
            if not 0 <= start < end <= width:
                violations.append(
                    f"contract {section}.{group}: expected slice [{start}:{end}] within {feature_key} shape [{width}]"
                )
    for camera, mapping in contract.get("video", {}).items():
        key = mapping.get("original_key", camera)
        if features.get(key, {}).get("dtype") not in _VISUAL_DTYPES:
            violations.append(f"contract video.{camera}: expected video feature {key}, got {_dtype(features, key)}")
    for annotation, mapping in contract.get("annotation", {}).items():
        key = mapping.get("original_key")
        if key is not None and key not in features:
            violations.append(f"contract annotation.{annotation}: expected feature {key}, got none")
    return violations


def _dtype(features: Mapping[str, Any], key: str) -> str:
    return str(features[key].get("dtype")) if key in features else "none"


def _resolution_violations(features: Mapping[str, Any]) -> list[str]:
    violations = []
    for key, feature in features.items():
        encoded = feature.get("info") or {}
        if feature.get("dtype") != "video" or "video.height" not in encoded:
            continue
        declared = dict(
            zip(feature.get("names") or ["height", "width", "channels"], feature.get("shape", []), strict=False)
        )
        expected = (declared.get("height"), declared.get("width"), declared.get("channels"))
        actual = (encoded.get("video.height"), encoded.get("video.width"), encoded.get("video.channels"))
        if expected != actual:
            violations.append(
                f"{key}: expected encoded video {'x'.join(map(str, expected))} from its shape, "
                f"got {'x'.join(map(str, actual))}"
            )
    return violations


def _stats_violations(stats: Mapping[str, Any] | None) -> list[str]:
    if stats is None:
        return ["meta/stats.json: missing"]
    violations = []
    for feature in _CONTRACT_VECTORS.values():
        feature_stats = stats.get(feature)
        if not isinstance(feature_stats, Mapping):
            violations.append(f"stats {feature}: missing")
            continue
        for key in _STAT_KEYS:
            if key not in feature_stats:
                continue
            values = list(_flatten(feature_stats[key]))
            bad = [position for position, value in enumerate(values) if not _finite(value)]
            if bad:
                shown = ", ".join(sorted({str(values[position]) for position in bad}))
                violations.append(f"stats {feature}.{key}: expected finite values, got {shown} at {bad[:10]}")
        # the zero-filled placeholder pi0.5 fails on; one constant dimension is fine, lerobot substitutes an epsilon
        minimum, maximum = list(_flatten(feature_stats.get("min", []))), list(_flatten(feature_stats.get("max", [])))
        if minimum and minimum == maximum:
            violations.append(f"stats {feature}: expected non-zero spread, got min == max in every dimension")
    return violations


def _flatten(value: object) -> Iterator[object]:
    if isinstance(value, list):
        for item in value:
            yield from _flatten(item)
    else:
        yield value


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)

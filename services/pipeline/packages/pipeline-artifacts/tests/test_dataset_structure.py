from __future__ import annotations

import ast
import copy
import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from pipeline_artifacts import dataset_structure
from pipeline_artifacts.dataset_structure import (
    DatasetInventory,
    EpisodeMeta,
    data_file_path,
    dataset_violations,
    episodes_by_task,
)

CONTRACT: dict[str, Any] = {
    "state": {"arm": {"start": 0, "end": 3}, "gripper": {"start": 3, "end": 4}},
    "action": {"arm": {"start": 0, "end": 2}},
    "video": {"head": {"original_key": "observation.images.head"}},
    "annotation": {"human.task_description": {"original_key": "task_index"}},
}


def valid_inventory() -> DatasetInventory:
    video = {"observation.images.head": (0, 0)}
    return DatasetInventory(
        episodes=(
            EpisodeMeta(index=0, task="pick", length=10, data_file=(0, 0), video_files=video),
            EpisodeMeta(index=1, task="pick", length=12, data_file=(0, 0), video_files=video),
        ),
        info={
            "codebase_version": "v3.0",
            "total_episodes": 2,
            "total_frames": 22,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": {
                "observation.state": {"dtype": "float32", "shape": [4]},
                "action": {"dtype": "float32", "shape": [2]},
                "observation.images.head": {
                    "dtype": "video",
                    "shape": [480, 640, 3],
                    "info": {"video.height": 480, "video.width": 640, "video.channels": 3},
                },
                "task_index": {"dtype": "int64", "shape": [1]},
            },
        },
        stats={
            "observation.state": {"mean": [0.0] * 4, "std": [1.0] * 4, "min": [-1.0] * 4, "max": [1.0] * 4},
            "action": {"mean": [0.0] * 2, "std": [1.0] * 2, "min": [-1.0] * 2, "max": [1.0] * 2},
        },
        files={
            "data/chunk-000/file-000.parquet": 2048,
            "videos/observation.images.head/chunk-000/file-000.mp4": 4096,
        },
    )


def _info(update: Callable[[dict[str, Any]], None]) -> Callable[[DatasetInventory], DatasetInventory]:
    def mutate(inventory: DatasetInventory) -> DatasetInventory:
        info = copy.deepcopy(dict(inventory.info or {}))
        update(info)
        return replace(inventory, info=info)

    return mutate


def _stats(update: Callable[[dict[str, Any]], None]) -> Callable[[DatasetInventory], DatasetInventory]:
    def mutate(inventory: DatasetInventory) -> DatasetInventory:
        stats = copy.deepcopy(dict(inventory.stats or {}))
        update(stats)
        return replace(inventory, stats=stats)

    return mutate


def _episodes(update: Callable[[list[EpisodeMeta]], None]) -> Callable[[DatasetInventory], DatasetInventory]:
    def mutate(inventory: DatasetInventory) -> DatasetInventory:
        episodes = list(inventory.episodes)
        update(episodes)
        return replace(inventory, episodes=tuple(episodes))

    return mutate


def _files(update: Callable[[dict[str, int]], None]) -> Callable[[DatasetInventory], DatasetInventory]:
    def mutate(inventory: DatasetInventory) -> DatasetInventory:
        files = dict(inventory.files)
        update(files)
        return replace(inventory, files=files)

    return mutate


DEFECTS: dict[str, tuple[Callable[[DatasetInventory], DatasetInventory], str]] = {
    "old codebase version": (
        _info(lambda info: info.update(codebase_version="v2.1")),
        "codebase_version: expected v3.0, got v2.1; convert a copy with lerobot's convert_dataset_v21_to_v30",
    ),
    "missing info.json": (lambda inventory: replace(inventory, info=None), "meta/info.json: missing"),
    "episode count": (_info(lambda info: info.update(total_episodes=3)), "total_episodes: expected 3, got 2"),
    "frame count": (_info(lambda info: info.update(total_frames=30)), "total_frames: expected 30, got 22"),
    "index gap": (
        _episodes(lambda episodes: episodes.__setitem__(1, replace(episodes[1], index=2))),
        "episode_index: expected contiguous 0..1, got gaps or duplicates at [2]",
    ),
    "missing data file": (
        _files(lambda files: files.pop("data/chunk-000/file-000.parquet")),
        "data/chunk-000/file-000.parquet: missing, referenced by 2 episodes (first 0)",
    ),
    "empty video file": (
        _files(lambda files: files.update({"videos/observation.images.head/chunk-000/file-000.mp4": 0})),
        "videos/observation.images.head/chunk-000/file-000.mp4: empty, referenced by 2 episodes (first 0)",
    ),
    "episode without a video reference": (
        _episodes(lambda episodes: episodes.__setitem__(0, replace(episodes[0], video_files={}))),
        "observation.images.head: no file reference in 1 episode (0)",
    ),
    "missing data path template": (
        _info(lambda info: info.pop("data_path")),
        "data_path: missing from meta/info.json",
    ),
    "missing video path template": (
        _info(lambda info: info.pop("video_path")),
        "video_path: missing from meta/info.json",
    ),
    "state slice beyond shape": (
        _info(lambda info: info["features"]["observation.state"].update(shape=[3])),
        "contract state.gripper: expected slice [3:4] within observation.state shape [3]",
    ),
    "camera not a video feature": (
        _info(lambda info: info["features"].pop("observation.images.head")),
        "contract video.head: expected video feature observation.images.head, got none",
    ),
    "resolution mismatch": (
        _info(lambda info: info["features"]["observation.images.head"]["info"].update({"video.height": 720})),
        "observation.images.head: expected encoded video 480x640x3 from its shape, got 720x640x3",
    ),
    "missing stats": (lambda inventory: replace(inventory, stats=None), "meta/stats.json: missing"),
    "non-finite stats": (
        _stats(lambda stats: stats["action"]["std"].__setitem__(1, math.nan)),
        "stats action.std: expected finite values, got nan at [1]",
    ),
    "collapsed stats": (
        _stats(lambda stats: stats["observation.state"].update(min=[0.0] * 4, max=[0.0] * 4)),
        "stats observation.state: expected non-zero spread, got min == max in every dimension",
    ),
}


def test_a_well_formed_dataset_has_no_violations() -> None:
    assert dataset_violations(valid_inventory(), CONTRACT, codebase_version="v3.0") == []


def test_a_dataset_with_no_modality_contract_skips_the_contract_sub_checks() -> None:
    # pi0.5 datasets carry no meta/modality.json today; an empty contract mapping must not itself be a violation
    assert dataset_violations(valid_inventory(), {}, codebase_version="v3.0") == []


@pytest.mark.parametrize("defect", DEFECTS, ids=list(DEFECTS))
def test_each_defect_class_is_named_with_expected_and_actual(defect: str) -> None:
    mutate, message = DEFECTS[defect]

    assert dataset_violations(mutate(valid_inventory()), CONTRACT, codebase_version="v3.0") == [message]


def test_episodes_by_task_groups_in_index_order() -> None:
    episodes = (
        EpisodeMeta(index=1, task="place", length=6),
        EpisodeMeta(index=0, task="pick", length=5),
        EpisodeMeta(index=2, task="pick", length=7),
    )

    grouped = episodes_by_task(episodes)

    assert [episode.index for episode in grouped["pick"]] == [0, 2]
    assert [episode.index for episode in grouped["place"]] == [1]


def test_data_file_path_fills_the_info_template() -> None:
    info = {"data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"}

    assert data_file_path(info, (1, 12)) == "data/chunk-001/file-012.parquet"


def test_structural_checks_import_no_io_or_decoding_libraries() -> None:
    tree = ast.parse(Path(dataset_structure.__file__).read_text())
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names} | {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    }

    assert not {module for module in imported if module.split(".", 1)[0] in {"json", "pathlib", "pyarrow", "os"}}

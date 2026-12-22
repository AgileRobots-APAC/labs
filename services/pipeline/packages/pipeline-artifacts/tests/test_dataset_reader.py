from __future__ import annotations

import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline_artifacts.dataset_reader import (
    DatasetStructureError,
    read_episodes,
    read_json,
    read_local_dataset_inventory,
    read_local_frame_ranges,
)


def _episodes_parquet(tasks: list[str], lengths: list[int]) -> bytes:
    count = len(tasks)
    table = pa.table(
        {
            "episode_index": list(range(count)),
            "tasks": [[task] for task in tasks],
            "length": lengths,
            "data/chunk_index": [0] * count,
            "data/file_index": [0] * count,
        }
    )
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    return buffer.getvalue()


def test_read_episodes_decodes_parquet_rows_in_index_order() -> None:
    content = _episodes_parquet(["pick", "place"], [5, 6])

    episodes = read_episodes([content])

    assert [(episode.index, episode.task, episode.length) for episode in episodes] == [(0, "pick", 5), (1, "place", 6)]


def test_read_episodes_decodes_the_declared_frame_range_when_meta_has_one() -> None:
    buffer = io.BytesIO()
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 1],
                "tasks": [["pick"], ["place"]],
                "length": [5, 6],
                "dataset_from_index": [0, 5],
                "dataset_to_index": [5, 11],
            }
        ),
        buffer,
    )

    episodes = read_episodes([buffer.getvalue()])

    assert [episode.frame_range for episode in episodes] == [(0, 5), (5, 11)]


def test_read_episodes_leaves_the_frame_range_unset_when_meta_has_none() -> None:
    episodes = read_episodes([_episodes_parquet(["pick"], [5])])

    assert episodes[0].frame_range is None


def test_read_episodes_decodes_each_videos_time_span_within_its_file() -> None:
    camera = "observation.images.head"
    buffer = io.BytesIO()
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 1],
                "tasks": [["pick"], ["place"]],
                "length": [5, 6],
                f"videos/{camera}/chunk_index": [0, 0],
                f"videos/{camera}/file_index": [0, 0],
                f"videos/{camera}/from_timestamp": [0.0, 0.25],
                f"videos/{camera}/to_timestamp": [0.25, 0.55],
            }
        ),
        buffer,
    )

    episodes = read_episodes([buffer.getvalue()])

    assert [episode.video_spans for episode in episodes] == [{camera: (0.0, 0.25)}, {camera: (0.25, 0.55)}]


def test_read_episodes_names_missing_required_columns() -> None:
    buffer = io.BytesIO()
    pq.write_table(pa.table({"episode_index": [0]}), buffer)

    with pytest.raises(DatasetStructureError, match=r"missing columns.*tasks"):
        read_episodes([buffer.getvalue()])


def test_read_json_returns_none_for_absent_content() -> None:
    assert read_json(None, "meta/info.json") is None


def test_read_json_decodes_a_json_object() -> None:
    assert read_json(json.dumps({"a": 1}).encode(), "meta/info.json") == {"a": 1}


def test_read_json_names_content_that_is_not_a_json_object() -> None:
    with pytest.raises(DatasetStructureError, match=r"meta/info\.json: not a JSON object"):
        read_json(b"not json", "meta/info.json")


def _write_local_dataset(root: Path) -> Path:
    dataset = root / "boxes"
    (dataset / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (dataset / "data" / "chunk-000").mkdir(parents=True)
    (dataset / "videos" / "head" / "chunk-000").mkdir(parents=True)
    (dataset / "meta" / "episodes" / "chunk-000" / "file-000.parquet").write_bytes(
        _episodes_parquet(["pick", "place"], [5, 6])
    )
    (dataset / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0"}))
    (dataset / "meta" / "stats.json").write_text(json.dumps({"action": {"mean": [0.0]}}))
    (dataset / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"parquet-bytes")
    (dataset / "videos" / "head" / "chunk-000" / "file-000.mp4").write_bytes(b"mp4-bytes")
    return dataset


def test_read_local_dataset_inventory_reads_episodes_meta_and_content_file_sizes(tmp_path: Path) -> None:
    dataset = _write_local_dataset(tmp_path)

    inventory = read_local_dataset_inventory(dataset)

    assert [(episode.index, episode.task) for episode in inventory.episodes] == [(0, "pick"), (1, "place")]
    assert inventory.info == {"codebase_version": "v3.0"}
    assert inventory.stats == {"action": {"mean": [0.0]}}
    assert inventory.files == {
        "data/chunk-000/file-000.parquet": len(b"parquet-bytes"),
        "videos/head/chunk-000/file-000.mp4": len(b"mp4-bytes"),
    }


def test_read_local_dataset_inventory_tolerates_missing_info_and_stats(tmp_path: Path) -> None:
    dataset = _write_local_dataset(tmp_path)
    (dataset / "meta" / "info.json").unlink()
    (dataset / "meta" / "stats.json").unlink()

    inventory = read_local_dataset_inventory(dataset)

    assert (inventory.info, inventory.stats) == (None, None)


def test_read_local_dataset_inventory_names_a_dataset_with_no_episode_metadata(tmp_path: Path) -> None:
    (tmp_path / "empty" / "meta").mkdir(parents=True)

    with pytest.raises(DatasetStructureError, match=r"no episode metadata under .*empty/meta/episodes"):
        read_local_dataset_inventory(tmp_path / "empty")


def test_read_local_frame_ranges_spans_each_episodes_global_frame_indices(tmp_path: Path) -> None:
    path = tmp_path / "file-000.parquet"
    pq.write_table(
        pa.table({"episode_index": [3, 3, 3, 4, 4], "index": [10, 11, 12, 13, 14], "action": [0.0] * 5}), path
    )

    assert read_local_frame_ranges(path) == {3: (10, 13), 4: (13, 15)}

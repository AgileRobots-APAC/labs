from __future__ import annotations

import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

CAMERA = "observation.images.head"
HYPERPARAMS = {
    "policy": "gr00t",
    "steps": 20,
    "batch_size": 1,
    "learning_rate": 0.0001,
    "save_freq": 10,
    "log_freq": 10,
}
CONTRACT = {
    "state": {"arm": {"start": 0, "end": 2}},
    "action": {"arm": {"start": 0, "end": 2}},
    "video": {"head": {"original_key": CAMERA}},
}


def episodes_parquet(tasks: list[str], lengths: list[int], first_index: int = 0) -> bytes:
    count = len(tasks)
    table = pa.table(
        {
            "episode_index": list(range(first_index, first_index + count)),
            "tasks": [[task] for task in tasks],
            "length": lengths,
            "data/chunk_index": [0] * count,
            "data/file_index": [0] * count,
            f"videos/{CAMERA}/chunk_index": [0] * count,
            f"videos/{CAMERA}/file_index": [0] * count,
            "stats/action/mean": [[0.0, 0.0]] * count,
        }
    )
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    return buffer.getvalue()


def write_episodes(dataset: Path, name: str, content: bytes) -> None:
    path = dataset / "meta" / "episodes" / "chunk-000" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def dataset_files(tasks: list[str], lengths: list[int]) -> dict[str, bytes]:
    """A minimal lerobot v3.0 dataset as dataset-relative path -> content."""
    feature = {"dtype": "float32", "shape": [2]}
    info = {
        "codebase_version": "v3.0",
        "total_episodes": len(tasks),
        "total_frames": sum(lengths),
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": feature,
            "action": feature,
            CAMERA: {
                "dtype": "video",
                "shape": [48, 64, 3],
                "names": ["height", "width", "channels"],
                "info": {"video.height": 48, "video.width": 64, "video.channels": 3},
            },
        },
    }
    vector_stats = {"mean": [0.0, 0.0], "std": [1.0, 1.0], "min": [-1.0, -1.0], "max": [1.0, 1.0]}
    return {
        "meta/info.json": json.dumps(info).encode(),
        "meta/stats.json": json.dumps({"observation.state": vector_stats, "action": vector_stats}).encode(),
        "meta/episodes/chunk-000/file-000.parquet": episodes_parquet(tasks, lengths),
        "data/chunk-000/file-000.parquet": b"parquet",
        f"videos/{CAMERA}/chunk-000/file-000.mp4": b"mp4",
    }


def write_dataset(dataset: Path, files: dict[str, bytes]) -> None:
    for relative, content in files.items():
        path = dataset / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

from __future__ import annotations

import hashlib
from pathlib import Path

from pipeline_artifacts.manifest import DatasetManifest, content_digest
from pipeline_artifacts.manifest_verification import (
    dataset_inventory_violations,
    file_sha256,
    first_content_mismatch,
)

CONTRACT: dict[str, object] = {"version": 1}


def _manifest(files: dict[str, bytes]) -> DatasetManifest:
    return DatasetManifest.model_validate(
        {
            "manifest_version": 1,
            "producer": {"service": "dataset-builder", "version": "abc"},
            "files": [
                {"path": path, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
                for path, content in files.items()
            ],
            "dataset": {
                "format": "lerobot",
                "codebase_version": "v3.0",
                "fps": 30,
                "episodes": [{"index": 0, "task": "pick", "length": 10}],
                "source_episode_ids": ["ep-0"],
                "policy_contract": {"policy_type": "gr00t", "content": CONTRACT, "digest": content_digest(CONTRACT)},
            },
        }
    )


PAYLOAD = {"meta/info.json": b"{}", "data/chunk-000/file-000.parquet": b"rows", "videos/cam/file-000.mp4": b"frames"}


def test_inventory_matching_the_manifest_has_no_violations() -> None:
    sizes = {path: len(content) for path, content in PAYLOAD.items()} | {".labs-manifest.json": 9, ".stage_complete": 0}

    assert dataset_inventory_violations(_manifest(PAYLOAD), sizes) == []


def test_inventory_names_missing_resized_and_extra_content_files() -> None:
    sizes = {
        "meta/info.json": 2,
        "data/chunk-000/file-000.parquet": 3,
        "data/chunk-000/file-001.parquet": 4,
    }

    assert dataset_inventory_violations(_manifest(PAYLOAD), sizes) == [
        "data/chunk-000/file-000.parquet: manifest size 4, found 3",
        "videos/cam/file-000.mp4: missing",
        "data/chunk-000/file-001.parquet: not in the manifest",
    ]


def test_inventory_refuses_unlisted_files_outside_data_and_videos() -> None:
    # lerobot globs meta/episodes like data/, and RA-BC reads sarm_progress.parquet from the root
    extras = {"meta/episodes/chunk-000/file-001.parquet": 5, "sarm_progress.parquet": 6}
    sizes = {path: len(content) for path, content in PAYLOAD.items()} | extras

    assert dataset_inventory_violations(_manifest(PAYLOAD), sizes) == [
        "meta/episodes/chunk-000/file-001.parquet: not in the manifest",
        "sarm_progress.parquet: not in the manifest",
    ]


def _write(root: Path, files: dict[str, bytes]) -> None:
    for path, content in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(content)


def test_content_matching_the_manifest_has_no_mismatch(tmp_path: Path) -> None:
    _write(tmp_path, PAYLOAD)

    assert first_content_mismatch(tmp_path, _manifest(PAYLOAD)) is None


def test_content_names_the_first_file_whose_bytes_changed_at_the_same_size(tmp_path: Path) -> None:
    _write(tmp_path, PAYLOAD | {"videos/cam/file-000.mp4": b"framez"})

    assert first_content_mismatch(tmp_path, _manifest(PAYLOAD)) == "videos/cam/file-000.mp4"


def test_content_names_a_missing_file(tmp_path: Path) -> None:
    _write(tmp_path, {"meta/info.json": b"{}", "videos/cam/file-000.mp4": b"frames"})

    assert first_content_mismatch(tmp_path, _manifest(PAYLOAD)) == "data/chunk-000/file-000.parquet"


def test_file_sha256_is_the_hex_digest_of_the_bytes(tmp_path: Path) -> None:
    (tmp_path / "blob").write_bytes(b"x" * 3_000_000)

    assert file_sha256(tmp_path / "blob") == hashlib.sha256(b"x" * 3_000_000).hexdigest()

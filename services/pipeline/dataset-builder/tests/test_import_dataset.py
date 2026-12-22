from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from av1_videos import write_av1_video
from conftest import write_contract
from pipeline_artifacts.manifest import parse_manifest

import import_dataset

CAMERA = "observation.images.head"
CONTRACT_DATA: dict[str, Any] = {
    "version": 1,
    "policy": {"control_rate_hz": 20, "dtype": "float32"},
    "action_buffer": {"chunk_size": 16, "overlap": 8},
    "cameras": [{"policy_key": "head", "topic": "/head/camera/color/image_raw", "shape": [48, 64, 3], "resize": True}],
    "state": [
        {
            "policy_key": "arm",
            "topic": "/arm/joint_states",
            "message_type": "sensor_msgs/JointState",
            "field": "position",
            "element_names": ["joint1", "joint2"],
        }
    ],
    "action": [
        {
            "policy_key": "arm",
            "topic": "/follower/joint_states",
            "message_type": "sensor_msgs/JointState",
            "field": "position",
            "element_names": ["joint1", "joint2"],
        }
    ],
}


def _episodes_parquet() -> bytes:
    table = pa.table(
        {
            "episode_index": [0],
            "tasks": [["pick"]],
            "length": [5],
            "data/chunk_index": [0],
            "data/file_index": [0],
            f"videos/{CAMERA}/chunk_index": [0],
            f"videos/{CAMERA}/file_index": [0],
            f"videos/{CAMERA}/from_timestamp": [0.0],
            f"videos/{CAMERA}/to_timestamp": [0.25],
        }
    )
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    return buffer.getvalue()


def _write_source_dataset(root: Path, *, fps: int = 20, broken_frames: tuple[int, ...] = ()) -> Path:
    source = root / "source"
    (source / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (source / "data" / "chunk-000").mkdir(parents=True)
    (source / "videos" / CAMERA / "chunk-000").mkdir(parents=True)

    info = {
        "codebase_version": "v3.0",
        "fps": fps,
        "total_episodes": 1,
        "total_frames": 5,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [2]},
            "action": {"dtype": "float32", "shape": [2]},
            CAMERA: {
                "dtype": "video",
                "shape": [48, 64, 3],
                "names": ["height", "width", "channels"],
                "info": {"video.height": 48, "video.width": 64, "video.channels": 3},
            },
        },
    }
    vector_stats = {"mean": [0.0, 0.0], "std": [1.0, 1.0], "min": [-1.0, -1.0], "max": [1.0, 1.0]}
    (source / "meta" / "info.json").write_text(json.dumps(info))
    (source / "meta" / "stats.json").write_text(json.dumps({"observation.state": vector_stats, "action": vector_stats}))
    (source / "meta" / "episodes" / "chunk-000" / "file-000.parquet").write_bytes(_episodes_parquet())
    (source / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"parquet-bytes")
    write_av1_video(source / "videos" / CAMERA / "chunk-000" / "file-000.mp4", 5, broken=broken_frames)
    return source


def _args(source: Path, contract_path: Path, output: Path, **overrides: object) -> argparse.Namespace:
    defaults: dict[str, object] = {
        "source": source,
        "dataset_name": "imported",
        "output": output,
        "contract": contract_path,
        "policy_type": "gr00t",
        "source_hf_repo": None,
        "source_hf_revision": None,
    }
    return argparse.Namespace(**(defaults | overrides))


class TestRunImport:
    def test_a_matching_dataset_is_imported_with_a_manifest_and_marker(self, tmp_path: Path) -> None:
        source = _write_source_dataset(tmp_path)
        contract_path = write_contract(tmp_path, CONTRACT_DATA)
        output = tmp_path / "datasets" / "imported"

        import_dataset.run_import(_args(source, contract_path, output))

        assert (output / ".labs-manifest.json").is_file()
        assert (output / ".stage_complete").is_file()
        manifest = parse_manifest((output / ".labs-manifest.json").read_bytes())
        assert manifest.producer.service == "dataset-import"
        assert manifest.producer.source == str(source)
        assert manifest.dataset.source_episode_ids == ("0",)
        assert not (output.parent / f".{output.name}.tmp").exists()
        # the source is never written to
        assert (source / "meta" / "info.json").is_file()

    def test_a_private_source_is_imported_readable_by_everyone(self, tmp_path: Path) -> None:
        source = _write_source_dataset(tmp_path)
        for path in source.rglob("*"):
            path.chmod(0o700 if path.is_dir() else 0o600)
        contract_path = write_contract(tmp_path, CONTRACT_DATA)
        output = tmp_path / "datasets" / "imported"

        import_dataset.run_import(_args(source, contract_path, output))

        # what the user staging it needs: read on every file, read and traverse on every directory
        for path in (output, *output.rglob("*")):
            needed = 0o555 if path.is_dir() else 0o444
            assert path.stat().st_mode & needed == needed, path

    def test_hub_provenance_flags_are_recorded_as_the_producer_source(self, tmp_path: Path) -> None:
        source = _write_source_dataset(tmp_path)
        contract_path = write_contract(tmp_path, CONTRACT_DATA)
        output = tmp_path / "datasets" / "imported"

        import_dataset.run_import(
            _args(source, contract_path, output, source_hf_repo="org/repo", source_hf_revision="v2")
        )

        manifest = parse_manifest((output / ".labs-manifest.json").read_bytes())
        assert manifest.producer.source == "hf:org/repo@v2"

    def test_hub_revision_defaults_to_main(self, tmp_path: Path) -> None:
        source = _write_source_dataset(tmp_path)
        contract_path = write_contract(tmp_path, CONTRACT_DATA)
        output = tmp_path / "datasets" / "imported"

        import_dataset.run_import(_args(source, contract_path, output, source_hf_repo="org/repo"))

        manifest = parse_manifest((output / ".labs-manifest.json").read_bytes())
        assert manifest.producer.source == "hf:org/repo@main"

    def test_a_contract_disagreeing_with_the_meta_is_refused_and_leaves_no_trace(self, tmp_path: Path) -> None:
        source = _write_source_dataset(tmp_path, fps=30)  # contract declares 20
        contract_path = write_contract(tmp_path, CONTRACT_DATA)
        output = tmp_path / "datasets" / "imported"

        with pytest.raises(ValueError, match=r"fps.*20.*30|fps.*30.*20"):
            import_dataset.run_import(_args(source, contract_path, output))

        assert not output.exists()
        assert not (output.parent / f".{output.name}.tmp").exists()
        assert (source / "meta" / "info.json").is_file()

    def test_a_missing_source_directory_is_refused(self, tmp_path: Path) -> None:
        contract_path = write_contract(tmp_path, CONTRACT_DATA)
        output = tmp_path / "datasets" / "imported"

        with pytest.raises(FileNotFoundError, match="not a directory"):
            import_dataset.run_import(_args(tmp_path / "absent", contract_path, output))

    def test_a_non_empty_output_directory_is_refused(self, tmp_path: Path) -> None:
        source = _write_source_dataset(tmp_path)
        contract_path = write_contract(tmp_path, CONTRACT_DATA)
        output = tmp_path / "datasets" / "imported"
        output.mkdir(parents=True)
        (output / "stale.txt").write_text("stale")

        with pytest.raises(ValueError, match="not empty"):
            import_dataset.run_import(_args(source, contract_path, output))


class TestOffsetCheck:
    def test_an_import_whose_meta_offsets_disagree_with_its_data_is_refused(self, tmp_path: Path) -> None:
        source = _write_source_dataset(tmp_path)
        episodes = source / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
        table = (
            pq.read_table(episodes)
            .append_column("dataset_from_index", pa.array([7]))
            .append_column("dataset_to_index", pa.array([12]))
        )
        pq.write_table(table, episodes)
        pq.write_table(
            pa.table({"episode_index": [0] * 5, "index": list(range(5))}),
            source / "data" / "chunk-000" / "file-000.parquet",
        )
        contract_path = write_contract(tmp_path, CONTRACT_DATA)

        with pytest.raises(ValueError, match=r"episode 0: meta/episodes has frame range \(7, 12\)"):
            import_dataset.run_import(_args(source, contract_path, tmp_path / "datasets" / "imported"))


class TestDecodeCheck:
    def test_an_import_with_undecodable_video_frames_is_refused_naming_them(self, tmp_path: Path) -> None:
        source = _write_source_dataset(tmp_path, broken_frames=(3,))
        contract_path = write_contract(tmp_path, CONTRACT_DATA)
        output = tmp_path / "datasets" / "imported"

        with pytest.raises(ValueError, match=rf"episode 0: frames 3 of videos/{CAMERA}/chunk-000/file-000.mp4 do not"):
            import_dataset.run_import(_args(source, contract_path, output))

        assert not output.exists()
        assert not (output.parent / f".{output.name}.tmp").exists()

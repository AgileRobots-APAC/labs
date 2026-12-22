from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from pipeline_artifacts.manifest import DatasetEpisode, DatasetManifest, content_digest, parse_manifest
from pipeline_configs import PolicyContract

from services.dataset_publisher import BuiltDataset, build_dataset_manifest, promote_built_dataset

EPISODES = (
    DatasetEpisode(index=0, task="pick", length=10),
    DatasetEpisode(index=1, task="place", length=12),
)
SOURCE_EPISODE_IDS = ("11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222")


def _write_built_dataset(root: Path) -> Path:
    built = root / "dataset"
    (built / "meta").mkdir(parents=True)
    (built / "data" / "chunk-000").mkdir(parents=True)
    (built / "videos" / "head" / "chunk-000").mkdir(parents=True)
    (built / "meta" / "info.json").write_text('{"codebase_version": "v3.0"}')
    (built / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"parquet-bytes")
    (built / "videos" / "head" / "chunk-000" / "file-000.mp4").write_bytes(b"mp4-bytes")
    return built


def _manifest(
    built_dir: Path, contract: PolicyContract, *, fps: int = 20, producer_source: str | None = None
) -> DatasetManifest:
    return build_dataset_manifest(
        built_dir,
        BuiltDataset(
            producer_service="dataset-builder",
            producer_version="deadbeef",
            policy_type="gr00t",
            contract=contract,
            format="lerobot",
            codebase_version="v3.0",
            fps=fps,
            episodes=EPISODES,
            source_episode_ids=SOURCE_EPISODE_IDS,
            producer_source=producer_source,
        ),
    )


class TestBuildDatasetManifest:
    def test_every_payload_file_is_hashed_and_sized(self, tmp_path: Path, contract: PolicyContract) -> None:
        built = _write_built_dataset(tmp_path)

        manifest = _manifest(built, contract)

        by_path = {file.path: file for file in manifest.files}
        assert set(by_path) == {
            "meta/info.json",
            "data/chunk-000/file-000.parquet",
            "videos/head/chunk-000/file-000.mp4",
        }
        parquet = by_path["data/chunk-000/file-000.parquet"]
        assert parquet.size == len(b"parquet-bytes")
        assert parquet.sha256 == hashlib.sha256(b"parquet-bytes").hexdigest()

    def test_files_are_listed_in_sorted_order(self, tmp_path: Path, contract: PolicyContract) -> None:
        built = _write_built_dataset(tmp_path)

        manifest = _manifest(built, contract)

        assert [file.path for file in manifest.files] == sorted(file.path for file in manifest.files)

    def test_episodes_and_their_source_ids_are_recorded_in_index_order(
        self, tmp_path: Path, contract: PolicyContract
    ) -> None:
        built = _write_built_dataset(tmp_path)

        manifest = _manifest(built, contract)

        assert [(episode.index, episode.task, episode.length) for episode in manifest.dataset.episodes] == [
            (0, "pick", 10),
            (1, "place", 12),
        ]
        assert manifest.dataset.source_episode_ids == SOURCE_EPISODE_IDS

    def test_fps_and_producer_are_recorded(self, tmp_path: Path, contract: PolicyContract) -> None:
        built = _write_built_dataset(tmp_path)

        manifest = _manifest(built, contract, fps=30)

        assert manifest.dataset.fps == 30
        assert manifest.producer.service == "dataset-builder"
        assert manifest.producer.version == "deadbeef"

    def test_an_imported_datasets_producer_records_its_source(self, tmp_path: Path, contract: PolicyContract) -> None:
        built = _write_built_dataset(tmp_path)

        manifest = _manifest(built, contract, producer_source="/mnt/hand-converted/Franka_Tube_Handling_01")

        assert manifest.producer.source == "/mnt/hand-converted/Franka_Tube_Handling_01"

    def test_the_frozen_contract_digest_matches_its_content(self, tmp_path: Path, contract: PolicyContract) -> None:
        built = _write_built_dataset(tmp_path)

        manifest = _manifest(built, contract)

        frozen = manifest.dataset.policy_contract
        assert frozen.policy_type == "gr00t"
        assert frozen.content == contract.model_dump(mode="json")
        assert frozen.digest == content_digest(frozen.content)

    def test_a_file_missing_from_disk_is_not_silently_dropped(self, tmp_path: Path, contract: PolicyContract) -> None:
        """A plausible wrong implementation only hashes files it expects, instead of walking the built directory."""
        built = _write_built_dataset(tmp_path)
        (built / "data" / "chunk-000" / "file-001.parquet").write_bytes(b"extra-episode-file")

        manifest = _manifest(built, contract)

        assert "data/chunk-000/file-001.parquet" in {file.path for file in manifest.files}

    def test_the_manifest_and_marker_are_excluded_from_the_file_list(
        self, tmp_path: Path, contract: PolicyContract
    ) -> None:
        built = _write_built_dataset(tmp_path)
        (built / ".labs-manifest.json").write_bytes(b"{}")
        (built / ".stage_complete").write_bytes(b"")

        manifest = _manifest(built, contract)

        assert {".labs-manifest.json", ".stage_complete"}.isdisjoint({file.path for file in manifest.files})


class TestPromoteBuiltDataset:
    def test_the_manifest_is_written_at_the_destination(self, tmp_path: Path, contract: PolicyContract) -> None:
        built = _write_built_dataset(tmp_path)
        manifest = _manifest(built, contract)
        destination = tmp_path / "final"

        promote_built_dataset(built, destination, manifest)

        assert parse_manifest((destination / ".labs-manifest.json").read_bytes()) == manifest

    def test_the_marker_is_written_after_the_manifest(
        self, tmp_path: Path, contract: PolicyContract, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built = _write_built_dataset(tmp_path)
        manifest = _manifest(built, contract)
        destination = tmp_path / "final"
        written: list[str] = []
        real_write_bytes = Path.write_bytes

        def spy_write_bytes(self: Path, data: bytes) -> int:
            written.append(self.name)
            return real_write_bytes(self, data)

        monkeypatch.setattr(Path, "write_bytes", spy_write_bytes)

        promote_built_dataset(built, destination, manifest)

        assert written == [".labs-manifest.json", ".stage_complete"]

    def test_the_temporary_directory_no_longer_exists_after_promotion(
        self, tmp_path: Path, contract: PolicyContract
    ) -> None:
        built = _write_built_dataset(tmp_path)
        manifest = _manifest(built, contract)
        destination = tmp_path / "final"

        promote_built_dataset(built, destination, manifest)

        assert not built.exists()

    def test_a_destination_that_already_exists_is_replaced(self, tmp_path: Path, contract: PolicyContract) -> None:
        built = _write_built_dataset(tmp_path)
        manifest = _manifest(built, contract)
        destination = tmp_path / "final"
        destination.mkdir()
        (destination / "stale.txt").write_text("stale")

        promote_built_dataset(built, destination, manifest)

        assert not (destination / "stale.txt").exists()
        assert (destination / ".labs-manifest.json").is_file()

    def test_a_destination_that_is_a_stale_file_is_replaced(self, tmp_path: Path, contract: PolicyContract) -> None:
        built = _write_built_dataset(tmp_path)
        manifest = _manifest(built, contract)
        destination = tmp_path / "final"
        destination.write_text("not a directory")

        promote_built_dataset(built, destination, manifest)

        assert destination.is_dir()
        assert (destination / ".labs-manifest.json").is_file()

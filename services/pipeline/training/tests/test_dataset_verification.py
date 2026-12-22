from __future__ import annotations

from manifest_fixture import PAYLOAD, write_manifested_dataset
from pipeline_artifacts.manifest import MANIFEST_FILENAME, manifest_digest

from training.domain.models import RUN_FAILURE_REASON
from training.trainer.dataset_verification import dataset_integrity_failure, record_launch_failure


def test_a_dataset_matching_its_pinned_manifest_passes(tmp_path) -> None:
    manifest = write_manifested_dataset(tmp_path)

    assert dataset_integrity_failure(tmp_path, manifest_digest(manifest)) is None


def test_one_changed_byte_fails_naming_the_path(tmp_path) -> None:
    path = "videos/observation.images.head/chunk-000/file-000.mp4"
    manifest = write_manifested_dataset(tmp_path, PAYLOAD | {path: b"framez"})

    assert dataset_integrity_failure(tmp_path, manifest_digest(manifest)) == f"dataset_integrity: {path}"


def test_a_parquet_file_added_after_submit_fails_because_lerobot_would_load_it(tmp_path) -> None:
    manifest = write_manifested_dataset(tmp_path, PAYLOAD | {"data/chunk-000/file-001.parquet": b"more"})

    failure = dataset_integrity_failure(tmp_path, manifest_digest(manifest))

    assert failure == "dataset_integrity: data/chunk-000/file-001.parquet"


def test_an_episodes_file_added_after_submit_fails_because_lerobot_would_load_it(tmp_path) -> None:
    extra = "meta/episodes/chunk-000/file-001.parquet"
    manifest = write_manifested_dataset(tmp_path, PAYLOAD | {extra: b"ranges"})

    assert dataset_integrity_failure(tmp_path, manifest_digest(manifest)) == f"dataset_integrity: {extra}"


def test_a_manifest_other_than_the_pinned_one_fails_naming_the_manifest(tmp_path) -> None:
    write_manifested_dataset(tmp_path)

    assert dataset_integrity_failure(tmp_path, "sha256:" + "0" * 64) == f"dataset_integrity: {MANIFEST_FILENAME}"


def test_a_missing_manifest_fails_naming_the_manifest(tmp_path) -> None:
    manifest = write_manifested_dataset(tmp_path)
    (tmp_path / MANIFEST_FILENAME).unlink()

    assert dataset_integrity_failure(tmp_path, manifest_digest(manifest)) == f"dataset_integrity: {MANIFEST_FILENAME}"


class RecordingSync:
    def __init__(self) -> None:
        self.uploads: list[bool] = []

    def restore(self, run) -> None:
        raise AssertionError("a failed launch restores nothing")

    def upload(self, run, *, complete: bool) -> None:
        self.uploads.append(complete)


def test_a_launch_failure_records_its_reason_for_the_service_and_syncs_it(tmp_path) -> None:
    sync = RecordingSync()

    exit_code = record_launch_failure(tmp_path / "run", "dataset_integrity: meta/info.json", sync)

    assert exit_code != 0
    assert (tmp_path / "run" / RUN_FAILURE_REASON).read_text() == "dataset_integrity: meta/info.json"
    assert sync.uploads == [False]

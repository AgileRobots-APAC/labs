from __future__ import annotations

import io

import pytest
from botocore.exceptions import ClientError
from manifest_fixture import PAYLOAD, dataset_manifest, write_manifested_dataset
from pipeline_artifacts.manifest import MANIFEST_FILENAME, manifest_digest, serialize_manifest

from training.adapters.dataset_routing import RoutedDatasetManifests
from training.adapters.local_dataset import LocalDatasetManifests
from training.adapters.s3_dataset import S3DatasetManifests
from training.application.errors import PreflightError


def test_local_manifest_reader_pins_a_dataset_whose_files_match(tmp_path) -> None:
    manifest = write_manifested_dataset(tmp_path / "boxes")

    verified = LocalDatasetManifests(tmp_path).read("local:boxes")

    assert verified.manifest_digest == manifest_digest(manifest)
    assert verified.policy_type == "gr00t"


def test_local_manifest_reader_names_a_file_added_under_videos(tmp_path) -> None:
    write_manifested_dataset(tmp_path / "boxes", PAYLOAD | {"videos/extra.mp4": b"x"})

    with pytest.raises(PreflightError, match=r"videos/extra\.mp4: not in the manifest"):
        LocalDatasetManifests(tmp_path).read("local:boxes")


def test_local_manifest_reader_refuses_an_unmanifested_dataset(tmp_path) -> None:
    (tmp_path / "boxes" / "meta").mkdir(parents=True)

    with pytest.raises(PreflightError, match="task dataset-import"):
        LocalDatasetManifests(tmp_path).read("local:boxes")


def test_local_manifest_reader_names_a_missing_dataset_rather_than_its_manifest(tmp_path) -> None:
    with pytest.raises(PreflightError, match="dataset local:boxes not found") as error:
        LocalDatasetManifests(tmp_path).read("local:boxes")

    assert "dataset-import" not in str(error.value)


def test_local_manifest_reader_rejects_paths_outside_the_root(tmp_path) -> None:
    with pytest.raises(PreflightError, match="cannot inspect dataset"):
        LocalDatasetManifests(tmp_path).read("local:../outside")


class FakeS3Client:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self._objects = objects

    def get_object(self, **kwargs: object) -> dict[str, object]:
        key = str(kwargs["Key"])
        if key not in self._objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "not found"}}, "GetObject")
        return {"Body": io.BytesIO(self._objects[key])}

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        prefix = str(kwargs["Prefix"])
        return {
            "Contents": [
                {"Key": key, "Size": len(body)} for key, body in self._objects.items() if key.startswith(prefix)
            ]
        }


def _staged(files: dict[str, bytes] = PAYLOAD) -> dict[str, bytes]:
    staged = {f"datasets/v1/{path}": content for path, content in files.items()}
    return staged | {
        f"datasets/v1/{MANIFEST_FILENAME}": serialize_manifest(dataset_manifest()),
        "datasets/v1/.stage_complete": b"",
    }


def test_s3_manifest_reader_pins_a_staged_dataset_from_one_listing() -> None:
    verified = S3DatasetManifests(FakeS3Client(_staged())).read("s3:bucket/datasets/v1")

    assert verified.manifest_digest == manifest_digest(dataset_manifest())


def test_s3_manifest_reader_names_a_resized_object() -> None:
    client = FakeS3Client(_staged(PAYLOAD | {"meta/info.json": b"{ }"}))

    with pytest.raises(PreflightError, match=r"meta/info\.json: manifest size 2, found 3"):
        S3DatasetManifests(client).read("s3:bucket/datasets/v1")


def test_s3_manifest_reader_refuses_a_prefix_without_a_manifest() -> None:
    client = FakeS3Client({"datasets/v1/meta/info.json": b"{}", "datasets/v1/.stage_complete": b""})

    with pytest.raises(PreflightError, match="task dataset-import"):
        S3DatasetManifests(client).read("s3:bucket/datasets/v1")


def test_routed_manifests_dispatch_on_the_ref_scheme(tmp_path) -> None:
    write_manifested_dataset(tmp_path / "boxes")
    routed = RoutedDatasetManifests(
        {"local": LocalDatasetManifests(tmp_path), "s3": S3DatasetManifests(FakeS3Client(_staged()))}
    )

    assert routed.read("local:boxes").manifest_digest == routed.read("s3:bucket/datasets/v1").manifest_digest
    with pytest.raises(PreflightError, match="no reader for scheme hub"):
        routed.read("hub:org/repo")

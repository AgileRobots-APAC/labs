from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any, BinaryIO, cast

import pytest

from pipeline_artifacts.manifest import MANIFEST_FILENAME, DatasetManifest, content_digest, serialize_manifest
from pipeline_artifacts.s3_staging import StagingError, s3_checksum_violations, stage_dataset

CONTRACT: dict[str, object] = {"version": 1}
PAYLOAD = {"meta/info.json": b"{}", "data/chunk-000/file-000.parquet": b"rows", "videos/cam/file-000.mp4": b"frames"}


def _b64_sha256(content: bytes) -> str:
    return base64.b64encode(hashlib.sha256(content).digest()).decode()


class ChecksumError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class FakeChecksumS3:
    """Keeps S3's checksum semantics: a PUT whose bytes disagree with ChecksumSHA256 is rejected."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.checksums: dict[str, str] = {}
        self.puts: list[str] = []

    def put_object(self, **kwargs: object) -> dict[str, str]:
        key, body, checksum = str(kwargs["Key"]), cast(bytes | BinaryIO, kwargs["Body"]), str(kwargs["ChecksumSHA256"])
        content = body if isinstance(body, bytes) else body.read()
        if _b64_sha256(content) != checksum:
            raise ChecksumError("BadDigest")
        self.puts.append(key)
        self.objects[key] = content
        self.checksums[key] = checksum
        return {"ChecksumSHA256": checksum}

    def head_object(self, **kwargs: object) -> dict[str, Any]:
        assert kwargs["ChecksumMode"] == "ENABLED"
        key = str(kwargs["Key"])
        if key not in self.objects:
            raise ChecksumError("404")
        head: dict[str, Any] = {"ContentLength": len(self.objects[key])}
        if key in self.checksums:
            head["ChecksumSHA256"] = self.checksums[key]
        return head

    def get_object(self, **kwargs: object) -> dict[str, Any]:
        return {"Body": _Body(self.objects[str(kwargs["Key"])])}

    def list_objects_v2(self, **kwargs: object) -> dict[str, Any]:
        prefix = str(kwargs["Prefix"])
        contents = [{"Key": key, "Size": len(body)} for key, body in self.objects.items() if key.startswith(prefix)]
        return {"Contents": contents}


class _Body:
    def __init__(self, content: bytes) -> None:
        self._content = content

    def read(self) -> bytes:
        return self._content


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


def _dataset(root: Path, files: dict[str, bytes] = PAYLOAD, manifested: dict[str, bytes] = PAYLOAD) -> Path:
    for path, content in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(content)
    (root / MANIFEST_FILENAME).write_bytes(serialize_manifest(_manifest(manifested)))
    (root / ".stage_complete").write_bytes(b"")
    return root


def test_staging_uploads_payload_with_sha256_checksums_then_the_manifest_then_the_marker(tmp_path: Path) -> None:
    client = FakeChecksumS3()

    manifest = stage_dataset(client, _dataset(tmp_path), "bucket", "datasets/v1")

    assert manifest == _manifest(PAYLOAD)
    assert sorted(client.puts[:3]) == sorted(f"datasets/v1/{path}" for path in PAYLOAD)
    assert client.puts[3:] == [f"datasets/v1/{MANIFEST_FILENAME}", "datasets/v1/.stage_complete"]
    assert client.objects[f"datasets/v1/{MANIFEST_FILENAME}"] == (tmp_path / MANIFEST_FILENAME).read_bytes()


def test_staged_dataset_verifies_against_object_checksums_without_a_download(tmp_path: Path) -> None:
    client = FakeChecksumS3()
    stage_dataset(client, _dataset(tmp_path), "bucket", "datasets/v1")
    client.get_object = None  # type: ignore[assignment,method-assign]

    assert s3_checksum_violations(client, "bucket", "datasets/v1", _manifest(PAYLOAD)) == []


def test_checksum_verification_names_objects_missing_without_checksum_or_with_other_content() -> None:
    client = FakeChecksumS3()
    client.objects = {"datasets/v1/meta/info.json": b"{}", "datasets/v1/videos/cam/file-000.mp4": b"framez"}
    client.checksums = {"datasets/v1/videos/cam/file-000.mp4": _b64_sha256(b"framez")}

    assert s3_checksum_violations(client, "bucket", "datasets/v1", _manifest(PAYLOAD)) == [
        "data/chunk-000/file-000.parquet: missing",
        "meta/info.json: no SHA-256 checksum stored",
        "videos/cam/file-000.mp4: stored SHA-256 differs from the manifest",
    ]


def test_staging_refuses_a_local_file_whose_content_disagrees_with_the_manifest(tmp_path: Path) -> None:
    client = FakeChecksumS3()
    dataset = _dataset(tmp_path, files=PAYLOAD | {"videos/cam/file-000.mp4": b"framez"})

    with pytest.raises(StagingError, match=r"videos/cam/file-000\.mp4: content differs from the manifest sha256"):
        stage_dataset(client, dataset, "bucket", "datasets/v1")

    assert "datasets/v1/.stage_complete" not in client.objects


def test_staging_refuses_a_dataset_without_a_manifest(tmp_path: Path) -> None:
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_bytes(b"{}")

    with pytest.raises(StagingError, match="task dataset-import"):
        stage_dataset(FakeChecksumS3(), tmp_path, "bucket", "datasets/v1")


def test_restaging_the_same_manifest_skips_objects_already_stored_with_their_checksum(tmp_path: Path) -> None:
    client = FakeChecksumS3()
    dataset = _dataset(tmp_path)
    stage_dataset(client, dataset, "bucket", "datasets/v1")
    del client.objects["datasets/v1/.stage_complete"]
    client.puts.clear()

    stage_dataset(client, dataset, "bucket", "datasets/v1")

    assert client.puts == [f"datasets/v1/{MANIFEST_FILENAME}", "datasets/v1/.stage_complete"]


def test_a_completed_version_is_never_overwritten_with_other_content(tmp_path: Path) -> None:
    client = FakeChecksumS3()
    stage_dataset(client, _dataset(tmp_path / "first"), "bucket", "datasets/v1")
    other = PAYLOAD | {"meta/info.json": b'{"fps":30}'}
    client.puts.clear()

    with pytest.raises(StagingError, match="already staged with manifest sha256:"):
        stage_dataset(client, _dataset(tmp_path / "second", files=other, manifested=other), "bucket", "datasets/v1")

    assert client.puts == []


def test_staging_refuses_unlisted_objects_left_under_the_prefix(tmp_path: Path) -> None:
    client = FakeChecksumS3()
    client.objects["datasets/v1/data/chunk-000/file-009.parquet"] = b"stale"

    with pytest.raises(StagingError, match=r"data/chunk-000/file-009\.parquet: not in the manifest"):
        stage_dataset(client, _dataset(tmp_path), "bucket", "datasets/v1")

    assert "datasets/v1/.stage_complete" not in client.objects

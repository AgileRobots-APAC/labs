from __future__ import annotations

from pathlib import Path

import pytest

from pipeline_artifacts import resolve_artifact, resolvers
from pipeline_artifacts.resolvers import S3Resolver
from pipeline_artifacts.s3 import list_s3_sizes


class FakeS3Client:
    def __init__(self, objects: dict[str, bytes], fail_key: str | None = None) -> None:
        self.objects = objects
        self.fail_key = fail_key
        self.downloads: list[str] = []

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        prefix = str(kwargs["Prefix"])
        return {"Contents": [{"Key": key} for key in self.objects if key.startswith(prefix)]}

    def download_file(self, bucket: str, key: str, destination: str) -> None:
        self.downloads.append(key)
        if key == self.fail_key:
            raise OSError("network interrupted")
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.objects[key])


def test_s3_resolver_requires_remote_completion_object_before_download(tmp_path: Path) -> None:
    client = FakeS3Client({"datasets/run/data.bin": b"partial"})

    with pytest.raises(FileNotFoundError, match="no completion object"):
        S3Resolver(client).resolve("bucket/datasets/run", tmp_path)

    assert client.downloads == []


def test_s3_resolver_promotes_complete_prefix_to_stable_staged_path(tmp_path: Path) -> None:
    client = FakeS3Client(
        {
            "datasets/run/data/chunk.bin": b"data",
            "datasets/run/.stage_complete": b"",
        }
    )
    resolver = S3Resolver(client)

    relative = resolver.resolve("bucket/datasets/run", tmp_path)

    assert relative == "s3__bucket__datasets__run"
    assert (tmp_path / relative / "data" / "chunk.bin").read_bytes() == b"data"
    assert (tmp_path / relative / ".stage_complete").is_file()
    assert resolver.staged("bucket/datasets/run", tmp_path) == relative


def test_s3_resolver_does_not_expose_failed_download_as_staged(tmp_path: Path) -> None:
    client = FakeS3Client(
        {
            "checkpoints/model/weights.bin": b"weights",
            "checkpoints/model/config.json": b"{}",
            "checkpoints/model/.publication_complete": b"",
        },
        fail_key="checkpoints/model/config.json",
    )
    resolver = S3Resolver(client)

    with pytest.raises(OSError, match="network interrupted"):
        resolver.resolve("bucket/checkpoints/model", tmp_path)

    assert resolver.staged("bucket/checkpoints/model", tmp_path) is None


def test_s3_resolver_reuses_completed_local_stage_without_remote_calls(tmp_path: Path) -> None:
    target = tmp_path / "s3__bucket__datasets__run"
    target.mkdir()
    (target / ".stage_complete").touch()
    client = FakeS3Client({})

    assert S3Resolver(client).resolve("bucket/datasets/run", tmp_path) == target.name
    assert client.downloads == []


def test_public_resolver_routes_s3_refs_to_s3_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeS3Client(
        {
            "datasets/run/data.bin": b"data",
            "datasets/run/.stage_complete": b"",
        }
    )
    monkeypatch.setattr(resolvers, "_default_s3_client", lambda: client)

    relative = resolve_artifact("s3:bucket/datasets/run", tmp_path)

    assert (tmp_path / relative / "data.bin").read_bytes() == b"data"


class PagedSizesClient:
    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        if kwargs.get("ContinuationToken") is None:
            return {"Contents": [{"Key": "run/a.bin", "Size": 3}], "NextContinuationToken": "page-2"}
        return {"Contents": [{"Key": "run/b.bin", "Size": 5}]}


def test_list_s3_sizes_follows_pagination() -> None:
    assert list_s3_sizes(PagedSizesClient(), "bucket", "run/") == {"run/a.bin": 3, "run/b.bin": 5}

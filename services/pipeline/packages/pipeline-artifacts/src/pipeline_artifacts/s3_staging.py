"""Stages a manifested dataset to S3 so every object carries the manifest's SHA-256 as its stored checksum"""

from __future__ import annotations

import argparse
import base64
import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast

from pipeline_artifacts.manifest import (
    MANIFEST_FILENAME,
    STAGE_COMPLETE_MARKER,
    DatasetManifest,
    ManifestFile,
    manifest_digest,
    parse_manifest,
)
from pipeline_artifacts.manifest_verification import manifest_file_violations, unlisted_dataset_violations
from pipeline_artifacts.refs import CompactRef, parse_ref
from pipeline_artifacts.s3 import list_s3_sizes

# S3's single-PUT limit; a multipart upload stores a composite checksum that no longer equals the file's sha256
_MAX_SINGLE_PUT_BYTES = 5 * 1024**3
_MISSING_CODES = frozenset({"404", "NoSuchKey", "NotFound"})


class StagingS3Client(Protocol):
    def list_objects_v2(self, **kwargs: object) -> dict[str, Any]: ...

    def get_object(self, **kwargs: object) -> dict[str, Any]: ...

    def head_object(self, **kwargs: object) -> dict[str, Any]: ...

    def put_object(self, **kwargs: object) -> object: ...


class StagingError(Exception):
    pass


def stage_dataset(client: StagingS3Client, dataset_dir: Path, bucket: str, prefix: str) -> DatasetManifest:
    """Uploads `dataset_dir` under `prefix` once; a completed prefix is immutable, so a re-run is a no-op or refusal"""
    manifest = _local_manifest(dataset_dir)
    _refuse_unstageable_files(dataset_dir, manifest)
    stored = {key.removeprefix(f"{prefix}/"): size for key, size in list_s3_sizes(client, bucket, f"{prefix}/").items()}
    if STAGE_COMPLETE_MARKER in stored:
        _refuse_other_staged_manifest(client, bucket, prefix, manifest)
        return manifest
    extras = unlisted_dataset_violations(manifest, stored)
    if extras:
        raise StagingError(f"s3:{bucket}/{prefix} holds objects from another staging: {'; '.join(extras)}")
    for file in manifest.files:
        if stored.get(file.path) != file.size or _object_violation(client, bucket, prefix, file) is not None:
            _put_file(client, bucket, f"{prefix}/{file.path}", dataset_dir / file.path, file)
    manifest_path = dataset_dir / MANIFEST_FILENAME
    _put(client, bucket, f"{prefix}/{MANIFEST_FILENAME}", manifest_path.read_bytes())
    violations = s3_checksum_violations(client, bucket, prefix, manifest)
    if violations:
        raise StagingError(f"s3:{bucket}/{prefix} does not verify against its manifest: {'; '.join(violations)}")
    _put(client, bucket, f"{prefix}/{STAGE_COMPLETE_MARKER}", b"")
    return manifest


def s3_checksum_violations(client: StagingS3Client, bucket: str, prefix: str, manifest: DatasetManifest) -> list[str]:
    """Compares each object's stored SHA-256 against the manifest, so content is verified without a download"""
    return [
        violation
        for file in manifest.files
        if (violation := _object_violation(client, bucket, prefix, file)) is not None
    ]


def _object_violation(client: StagingS3Client, bucket: str, prefix: str, file: ManifestFile) -> str | None:
    try:
        head = client.head_object(Bucket=bucket, Key=f"{prefix}/{file.path}", ChecksumMode="ENABLED")
    except Exception as error:
        if _error_code(error) in _MISSING_CODES:
            return f"{file.path}: missing"
        raise
    if head.get("ContentLength") != file.size:
        return f"{file.path}: manifest size {file.size}, stored {head.get('ContentLength')}"
    stored = head.get("ChecksumSHA256")
    if stored is None:
        return f"{file.path}: no SHA-256 checksum stored"
    if stored != _b64(file.sha256):
        return f"{file.path}: stored SHA-256 differs from the manifest"
    return None


def _local_manifest(dataset_dir: Path) -> DatasetManifest:
    path = dataset_dir / MANIFEST_FILENAME
    if not path.is_file():
        raise StagingError(f"{dataset_dir} has no {MANIFEST_FILENAME}; give it one with task dataset-import")
    manifest = parse_manifest(path.read_bytes())
    if not isinstance(manifest, DatasetManifest):
        raise StagingError(f"{path} describes a {manifest.kind}, not a dataset")
    return manifest


def _refuse_unstageable_files(dataset_dir: Path, manifest: DatasetManifest) -> None:
    local_sizes = {
        file.path: (dataset_dir / file.path).stat().st_size
        for file in manifest.files
        if (dataset_dir / file.path).is_file()
    }
    violations = manifest_file_violations(manifest.files, local_sizes)
    violations += [
        f"{file.path}: {file.size} bytes exceeds the {_MAX_SINGLE_PUT_BYTES} byte single-PUT limit"
        for file in manifest.files
        if file.size > _MAX_SINGLE_PUT_BYTES
    ]
    if violations:
        raise StagingError(f"{dataset_dir} cannot be staged: {'; '.join(violations)}")


def _refuse_other_staged_manifest(client: StagingS3Client, bucket: str, prefix: str, manifest: DatasetManifest) -> None:
    body = client.get_object(Bucket=bucket, Key=f"{prefix}/{MANIFEST_FILENAME}")["Body"].read()
    staged_digest = manifest_digest(parse_manifest(body))
    if staged_digest != manifest_digest(manifest):
        raise StagingError(
            f"s3:{bucket}/{prefix} is already staged with manifest {staged_digest}; "
            "stage this dataset under a new version"
        )


def _put_file(client: StagingS3Client, bucket: str, key: str, path: Path, file: ManifestFile) -> None:
    try:
        with path.open("rb") as body:
            client.put_object(Bucket=bucket, Key=key, Body=body, ChecksumSHA256=_b64(file.sha256))
    except Exception as error:
        if _error_code(error) == "BadDigest":
            raise StagingError(f"{file.path}: content differs from the manifest sha256") from error
        raise


def _put(client: StagingS3Client, bucket: str, key: str, content: bytes) -> None:
    client.put_object(Bucket=bucket, Key=key, Body=content, ChecksumSHA256=_b64_of(content))


def _b64(hex_digest: str) -> str:
    return base64.b64encode(bytes.fromhex(hex_digest)).decode()


def _b64_of(content: bytes) -> str:
    return base64.b64encode(hashlib.sha256(content).digest()).decode()


def _error_code(error: Exception) -> str | None:
    # botocore's ClientError shape, read structurally so the core package does not import botocore
    response = getattr(error, "response", None)
    return response.get("Error", {}).get("Code") if isinstance(response, dict) else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("destination", help="s3:<bucket>/<prefix>")
    arguments = parser.parse_args(argv)
    ref = parse_ref(arguments.destination)
    bucket, _, prefix = ref.value.partition("/")
    if ref.scheme != "s3" or not bucket or not prefix.strip("/"):
        parser.error(f"destination {arguments.destination!r} is not s3:<bucket>/<prefix>")
    import boto3  # type: ignore[import-not-found]

    client = cast(StagingS3Client, boto3.client("s3"))
    manifest = stage_dataset(client, arguments.dataset_dir, bucket, prefix.strip("/"))
    print(CompactRef.for_manifest(arguments.destination, manifest).render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

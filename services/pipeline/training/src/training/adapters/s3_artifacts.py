from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from botocore.exceptions import ClientError  # type: ignore[import-untyped]
from pipeline_artifacts.manifest import (
    MANIFEST_FILENAME,
    PUBLICATION_COMPLETE_MARKER,
    RUN_COMPLETE_MARKER,
    CheckpointManifest,
    ManifestFile,
    manifest_digest,
    serialize_manifest,
)
from pipeline_artifacts.refs import parse_ref
from pipeline_artifacts.s3 import list_s3_keys, list_s3_sizes

from training.adapters.checkpoint_inventory import local_checkpoint_files
from training.application.checkpoint_manifest import refuse_foreign_claim, verified_checkpoint_files
from training.application.ports import PublicationProgress
from training.domain.models import (
    CHECKPOINT_COMPLETE,
    CHECKPOINT_FILES,
    RUN_FAILURE_REASON,
    CheckpointRef,
    JobSpec,
    ProducedCheckpoint,
    PublishedCheckpointRef,
)


class S3ArtifactClient(Protocol):
    def list_objects_v2(self, **kwargs: object) -> dict[str, Any]: ...

    def get_object(self, **kwargs: object) -> dict[str, Any]: ...

    def copy(
        self,
        CopySource: dict[str, str],  # noqa: N803
        Bucket: str,  # noqa: N803
        Key: str,  # noqa: N803
        Callback: Callable[[int], None],  # noqa: N803
    ) -> None: ...

    def put_object(self, **kwargs: object) -> object: ...

    def upload_file(
        self,
        Filename: str,  # noqa: N803
        Bucket: str,  # noqa: N803
        Key: str,  # noqa: N803
        Callback: Callable[[int], None],  # noqa: N803
    ) -> None: ...


@dataclass(frozen=True)
class S3ArtifactConfig:
    private_bucket: str
    private_runs_prefix: str
    published_bucket: str
    published_prefix: str


class S3ArtifactStore:
    def __init__(self, client: S3ArtifactClient, config: S3ArtifactConfig) -> None:
        self._client = client
        self._config = config

    def committed_checkpoints(self, spec: JobSpec) -> list[ProducedCheckpoint]:
        checkpoints_prefix = f"{self._run_prefix(spec)}/checkpoints"
        keys = self._list_keys(self._config.private_bucket, checkpoints_prefix)
        committed: list[ProducedCheckpoint] = []
        for key in keys:
            relative = key.removeprefix(f"{checkpoints_prefix}/")
            step, separator, filename = relative.partition("/")
            if step.isdigit() and separator and filename == CHECKPOINT_COMPLETE:
                committed.append(
                    ProducedCheckpoint(
                        step=int(step),
                        path=f"s3://{self._config.private_bucket}/{checkpoints_prefix}/{step}",
                    )
                )
        return sorted(committed, key=lambda checkpoint: checkpoint.step)

    def run_complete(self, spec: JobSpec) -> bool:
        marker = f"{self._run_prefix(spec)}/{RUN_COMPLETE_MARKER}"
        return marker in self._list_keys(self._config.private_bucket, marker)

    def progress_lines(self, spec: JobSpec) -> list[str]:
        key = f"{self._run_prefix(spec)}/progress.jsonl"
        if key not in self._list_keys(self._config.private_bucket, key):
            return []
        body = self._client.get_object(Bucket=self._config.private_bucket, Key=key)["Body"].read()
        return bytes(body).decode().splitlines()

    def failure_reason(self, spec: JobSpec) -> str | None:
        key = f"{self._run_prefix(spec)}/{RUN_FAILURE_REASON}"
        if key not in self._list_keys(self._config.private_bucket, key):
            return None
        return bytes(self._client.get_object(Bucket=self._config.private_bucket, Key=key)["Body"].read()).decode()

    def checkpoint_files(self, spec: JobSpec, produced: ProducedCheckpoint) -> tuple[ManifestFile, ...]:
        local_source = Path(produced.path)
        if local_source.is_dir():
            return local_checkpoint_files(local_source)
        source_prefix = self._source_prefix(spec, produced)
        sizes = {
            key.removeprefix(source_prefix): size
            for key, size in list_s3_sizes(self._client, self._config.private_bucket, source_prefix).items()
        }
        raw = (
            self._get(self._config.private_bucket, f"{source_prefix}{CHECKPOINT_FILES}")
            if CHECKPOINT_FILES in sizes
            else None
        )
        return verified_checkpoint_files(raw, sizes, f"s3:{self._config.private_bucket}/{source_prefix}")

    def output_taken(self, spec: JobSpec) -> bool:
        bucket, prefix = self._output(spec.output)
        listing = self._client.list_objects_v2(Bucket=bucket, Prefix=f"{prefix}/", MaxKeys=1)
        return bool(listing.get("Contents"))

    def publish_checkpoint(
        self,
        spec: JobSpec,
        produced: ProducedCheckpoint,
        manifest: CheckpointManifest,
        progress: PublicationProgress,
    ) -> PublishedCheckpointRef:
        bucket, prefix = self._output(spec.output)
        keys = set(self._list_keys(bucket, f"{prefix}/"))
        completion_key = f"{prefix}/{PUBLICATION_COMPLETE_MARKER}"
        manifest_key = f"{prefix}/{MANIFEST_FILENAME}"
        # Claiming a completed prefix without a manifest would adopt its files as this job's, uncopied
        if manifest_key not in keys and completion_key in keys:
            raise FileExistsError(f"s3:{bucket}/{prefix} is complete without a manifest; choose another output")
        self._claim(bucket, prefix, manifest)
        published = PublishedCheckpointRef(uri=spec.output.uri, manifest_digest=manifest_digest(manifest))
        if completion_key in keys:
            return published

        transferred = _serialized(progress.transferred)
        progress.started(sum(file.size for file in manifest.files))
        local_source = Path(produced.path)
        source_prefix = None if local_source.is_dir() else self._source_prefix(spec, produced)
        for file in manifest.files:
            key = f"{prefix}/{file.path}"
            if source_prefix is None:
                self._client.upload_file(
                    Filename=str(local_source / file.path), Bucket=bucket, Key=key, Callback=transferred
                )
            else:
                # plain copy_object caps out at 5 GiB per source object; checkpoint weights exceed that
                self._client.copy(
                    CopySource={"Bucket": self._config.private_bucket, "Key": f"{source_prefix}{file.path}"},
                    Bucket=bucket,
                    Key=key,
                    Callback=transferred,
                )
            progress.object_copied()
        self._client.put_object(Bucket=bucket, Key=completion_key, Body=b"")
        return published

    def _claim(self, bucket: str, prefix: str, manifest: CheckpointManifest) -> None:
        # a conditional write: S3 creates the key only if absent, so one job owns the prefix
        key = f"{prefix}/{MANIFEST_FILENAME}"
        try:
            self._client.put_object(Bucket=bucket, Key=key, Body=serialize_manifest(manifest), IfNoneMatch="*")
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") != "PreconditionFailed":
                raise
            refuse_foreign_claim(f"s3:{bucket}/{prefix}", self._get(bucket, key), manifest)

    def _source_prefix(self, spec: JobSpec, produced: ProducedCheckpoint) -> str:
        # produced.path preserves the zero-padded step directory name (e.g. "001000") that
        # the trainer writes; produced.step is a plain int and would look up the wrong key
        step_directory = produced.path.rsplit("/", 1)[-1]
        return f"{self._run_prefix(spec)}/checkpoints/{step_directory}/"

    def _get(self, bucket: str, key: str) -> bytes:
        return bytes(self._client.get_object(Bucket=bucket, Key=key)["Body"].read())

    def _output(self, output: CheckpointRef) -> tuple[str, str]:
        parsed = parse_ref(output.uri)
        if parsed.scheme != "s3":
            raise ValueError(f"s3 artifact store cannot publish {output.uri!r}")
        bucket, separator, prefix = parsed.value.partition("/")
        expected = self._config.published_prefix.strip("/")
        parts = prefix.split("/")
        normalized = "/".join(PurePosixPath(prefix).parts)
        if (
            not separator
            or any(part in {"", ".", ".."} for part in parts)
            or bucket != self._config.published_bucket
            or normalized == expected
            or not normalized.startswith(f"{expected}/")
        ):
            raise ValueError(f"output {output.uri!r} is outside configured published prefix")
        return bucket, normalized

    def _run_prefix(self, spec: JobSpec) -> str:
        return f"{self._config.private_runs_prefix.strip('/')}/{spec.job_id}"

    def _list_keys(self, bucket: str, prefix: str) -> list[str]:
        return list_s3_keys(self._client, bucket, prefix)


def _serialized(callback: Callable[[int], None]) -> Callable[[int], None]:
    # s3transfer invokes Callback from its worker threads, one per part in flight
    lock = threading.Lock()

    def locked(byte_count: int) -> None:
        with lock:
            callback(byte_count)

    return locked

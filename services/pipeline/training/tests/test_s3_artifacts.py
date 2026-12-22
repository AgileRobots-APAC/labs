from __future__ import annotations

from pathlib import Path

import pytest
from botocore.exceptions import ClientError
from lerobot_fixture import HYPERPARAMS
from pipeline_artifacts.manifest import manifest_digest, parse_manifest
from publication_fixture import AbandonPublication, RecordingProgress, checkpoint_manifest_of, inventory_of

from training.adapters.s3_artifacts import S3ArtifactConfig, S3ArtifactStore
from training.application.errors import PublicationDestinationOwned
from training.domain.models import JobSpec, ProducedCheckpoint, PublishedCheckpointRef


class FakeS3Client:
    def __init__(self, objects: dict[tuple[str, str], bytes] | None = None) -> None:
        self.objects = objects or {}
        self.put_order: list[str] = []

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        bucket = str(kwargs["Bucket"])
        prefix = str(kwargs["Prefix"])
        return {
            "Contents": [
                {"Key": key, "Size": len(content)}
                for (object_bucket, key), content in self.objects.items()
                if object_bucket == bucket and key.startswith(prefix)
            ]
        }

    def get_object(self, **kwargs: object) -> dict[str, object]:
        return {"Body": Body(self.objects[(str(kwargs["Bucket"]), str(kwargs["Key"]))])}

    def copy(self, CopySource, Bucket, Key, Callback=None) -> None:  # noqa: N803
        content = self.objects[(CopySource["Bucket"], CopySource["Key"])]
        self.objects[(Bucket, Key)] = content
        self.put_order.append(Key)
        if Callback is not None:
            Callback(len(content))

    def put_object(self, **kwargs: object) -> None:
        key = (str(kwargs["Bucket"]), str(kwargs["Key"]))
        if kwargs.get("IfNoneMatch") == "*" and key in self.objects:
            raise ClientError({"Error": {"Code": "PreconditionFailed", "Message": "exists"}}, "PutObject")
        self.objects[key] = bytes(kwargs["Body"])
        self.put_order.append(key[1])

    def upload_file(self, Filename, Bucket, Key, Callback=None) -> None:  # noqa: N803
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()
        self.put_order.append(Key)
        if Callback is not None:
            Callback(len(self.objects[(Bucket, Key)]))


class PaginatedS3Client(FakeS3Client):
    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        if kwargs.get("ContinuationToken") is None:
            return {
                "Contents": [
                    {"Key": ".training/runs/job-01k4x4jj6f6n1w40e3y4gg7v9d/checkpoints/10/weights.bin", "Size": 3}
                ],
                "NextContinuationToken": "page-2",
            }
        return {
            "Contents": [
                {"Key": ".training/runs/job-01k4x4jj6f6n1w40e3y4gg7v9d/checkpoints/10/.checkpoint_complete", "Size": 0}
            ]
        }


class Body:
    def __init__(self, content: bytes) -> None:
        self._content = content

    def read(self) -> bytes:
        return self._content


def make_spec(**updates: object) -> JobSpec:
    values: dict[str, object] = {
        "job_id": "job-01k4x4jj6f6n1w40e3y4gg7v9d",
        "recipe_id": "gr00t",
        "backend": "aws_batch",
        "dataset": {"type": "stored", "uri": "s3:bucket/datasets/run", "manifest_digest": "sha256:" + "d" * 64},
        "policy_interface_digest": "sha256:" + "e" * 64,
        "base_checkpoint": {"uri": "s3:bucket/base/model"},
        "output": {"uri": "s3:bucket/published/model"},
        "hyperparams": HYPERPARAMS,
        "contract": {"content": {}, "digest": "sha256:contract"},
        "image_digest": "registry.example/training@sha256:abc",
        "trainer_version": "lerobot==0.7.0",
    }
    values.update(updates)
    return JobSpec.model_validate(values)


def make_store(client: FakeS3Client) -> S3ArtifactStore:
    return S3ArtifactStore(
        client,
        S3ArtifactConfig(
            private_bucket="bucket",
            private_runs_prefix=".training/runs",
            published_bucket="bucket",
            published_prefix="published",
        ),
    )


def test_s3_store_discovers_only_committed_checkpoints_and_run_completion() -> None:
    spec = make_spec()
    prefix = f".training/runs/{spec.job_id}"
    client = FakeS3Client(
        {
            ("bucket", f"{prefix}/checkpoints/10/weights.bin"): b"ten",
            ("bucket", f"{prefix}/checkpoints/10/.checkpoint_complete"): b"",
            ("bucket", f"{prefix}/checkpoints/20/weights.bin"): b"partial",
            ("bucket", f"{prefix}/.run_complete"): b"",
        }
    )

    store = make_store(client)

    assert [item.step for item in store.committed_checkpoints(spec)] == [10]
    assert store.run_complete(spec) is True


def test_s3_store_discovers_committed_checkpoints_across_pages() -> None:
    store = make_store(PaginatedS3Client())

    assert [item.step for item in store.committed_checkpoints(make_spec())] == [10]


WEIGHTS = {"weights.bin": b"weights", "config.json": b"{}"}
OTHER_JOB = "job-02k4x4jj6f6n1w40e3y4gg7v9d"


def committed(client: FakeS3Client, job_id: str, step: str = "10", files: dict[str, bytes] = WEIGHTS) -> None:
    source = f".training/runs/{job_id}/checkpoints/{step}"
    for path, content in files.items():
        client.objects[("bucket", f"{source}/{path}")] = content
    client.objects[("bucket", f"{source}/.checkpoint_files.json")] = inventory_of(files)
    client.objects[("bucket", f"{source}/.checkpoint_complete")] = b""


def publish(
    client: FakeS3Client, spec: JobSpec, progress: RecordingProgress | None = None, step: int = 10
) -> PublishedCheckpointRef:
    store = make_store(client)
    checkpoint = next(item for item in store.committed_checkpoints(spec) if item.step == step)
    manifest = checkpoint_manifest_of(spec.job_id, WEIGHTS, step)
    return store.publish_checkpoint(spec, checkpoint, manifest, progress or RecordingProgress())


def test_s3_checkpoint_files_come_from_the_synced_inventory() -> None:
    spec = make_spec()
    client = FakeS3Client()
    committed(client, spec.job_id)
    store = make_store(client)

    assert (
        store.checkpoint_files(spec, store.committed_checkpoints(spec)[0])
        == checkpoint_manifest_of(spec.job_id, WEIGHTS).files
    )


def test_s3_checkpoint_files_refuse_an_object_that_drifted_from_the_inventory() -> None:
    spec = make_spec()
    client = FakeS3Client()
    committed(client, spec.job_id)
    client.objects[("bucket", f".training/runs/{spec.job_id}/checkpoints/10/weights.bin")] = b"trunc"
    store = make_store(client)

    with pytest.raises(ValueError, match=r"weights\.bin: manifest size 7, found 5"):
        store.checkpoint_files(spec, store.committed_checkpoints(spec)[0])


def test_s3_publication_claims_with_the_manifest_then_copies_and_writes_completion_last() -> None:
    spec = make_spec()
    client = FakeS3Client()
    committed(client, spec.job_id)

    publish(client, spec)

    assert client.put_order[0] == "published/model/.labs-manifest.json"
    assert sorted(client.put_order[1:3]) == ["published/model/config.json", "published/model/weights.bin"]
    assert client.put_order[3:] == ["published/model/.publication_complete"]
    manifest = parse_manifest(client.objects[("bucket", "published/model/.labs-manifest.json")])
    assert manifest == checkpoint_manifest_of(spec.job_id, WEIGHTS)
    assert ("bucket", "published/model/.checkpoint_files.json") not in client.objects


def test_s3_publication_finds_zero_padded_checkpoint_directory() -> None:
    spec = make_spec()
    client = FakeS3Client()
    committed(client, spec.job_id, step="000010")

    publish(client, spec)

    assert client.objects[("bucket", "published/model/weights.bin")] == b"weights"


def test_s3_publication_retry_by_the_same_manifest_writes_nothing() -> None:
    spec = make_spec()
    client = FakeS3Client()
    committed(client, spec.job_id)
    publish(client, spec)
    put_count = len(client.put_order)

    publish(client, spec)

    assert len(client.put_order) == put_count


def test_s3_publication_and_its_retry_return_the_output_pinned_by_the_claimed_manifest() -> None:
    spec = make_spec()
    client = FakeS3Client()
    committed(client, spec.job_id)
    pinned = PublishedCheckpointRef(
        uri=spec.output.uri, manifest_digest=manifest_digest(checkpoint_manifest_of(spec.job_id, WEIGHTS))
    )

    assert publish(client, spec) == pinned
    assert publish(client, spec) == pinned


def test_s3_publication_to_a_prefix_claimed_by_another_job_fails_naming_the_owner() -> None:
    first = make_spec()
    client = FakeS3Client()
    committed(client, first.job_id)
    publish(client, first)
    second = make_spec(job_id=OTHER_JOB)
    committed(client, second.job_id)

    with pytest.raises(PublicationDestinationOwned, match=f"destination owned by {first.job_id}"):
        publish(client, second)


def test_s3_publication_abandoned_mid_copy_is_resumed_by_the_same_job_and_refused_to_others() -> None:
    spec = make_spec()
    client = FakeS3Client()
    committed(client, spec.job_id)
    with pytest.raises(AbandonPublication):
        publish(client, spec, RecordingProgress(abandon_after_objects=1))
    assert ("bucket", "published/model/.publication_complete") not in client.objects
    other = make_spec(job_id=OTHER_JOB)
    committed(client, other.job_id)

    with pytest.raises(PublicationDestinationOwned, match=f"destination owned by {spec.job_id}"):
        publish(client, other)
    publish(client, spec)

    assert ("bucket", "published/model/.publication_complete") in client.objects


def test_s3_a_completed_prefix_without_a_manifest_is_refused_not_adopted() -> None:
    spec = make_spec()
    client = FakeS3Client(
        {
            ("bucket", "published/model/weights.bin"): b"old",
            ("bucket", "published/model/.publication_complete"): b"",
        }
    )
    committed(client, spec.job_id)

    with pytest.raises(FileExistsError, match="complete without a manifest"):
        publish(client, spec)
    assert ("bucket", "published/model/.labs-manifest.json") not in client.objects


def test_s3_publication_uploads_a_local_checkpoint_payload(tmp_path) -> None:
    spec = make_spec(backend="local")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for path, content in WEIGHTS.items():
        (checkpoint / path).write_bytes(content)
    (checkpoint / ".checkpoint_files.json").write_bytes(inventory_of(WEIGHTS))
    (checkpoint / ".checkpoint_complete").touch()
    client = FakeS3Client()
    store = make_store(client)
    produced = ProducedCheckpoint(step=10, path=str(checkpoint))
    progress = RecordingProgress()

    files = store.checkpoint_files(spec, produced)
    store.publish_checkpoint(spec, produced, checkpoint_manifest_of(spec.job_id, WEIGHTS), progress)

    assert files == checkpoint_manifest_of(spec.job_id, WEIGHTS).files
    assert client.objects[("bucket", "published/model/weights.bin")] == b"weights"
    assert (progress.total_bytes, progress.transferred_bytes, progress.objects_copied) == (9, 9, 2)


def test_s3_publication_rejects_parent_segments_inside_published_prefix() -> None:
    spec = make_spec(output={"uri": "s3:bucket/published/../outside"})
    client = FakeS3Client()
    committed(client, spec.job_id)

    with pytest.raises(ValueError, match="outside configured published prefix"):
        publish(client, spec)


def test_progress_lines_come_from_the_synced_private_run_and_default_to_none() -> None:
    spec = make_spec()
    client = FakeS3Client()
    store = make_store(client)

    assert store.progress_lines(spec) == []
    client.objects[("bucket", f".training/runs/{spec.job_id}/progress.jsonl")] = b'{"event":"step","step":10}\n'

    assert store.progress_lines(spec) == ['{"event":"step","step":10}']


def test_failure_reason_comes_from_the_synced_private_run_and_defaults_to_none() -> None:
    spec = make_spec()
    client = FakeS3Client()
    store = make_store(client)

    assert store.failure_reason(spec) is None
    client.objects[("bucket", f".training/runs/{spec.job_id}/failure_reason.txt")] = b"dataset_integrity: x"

    assert store.failure_reason(spec) == "dataset_integrity: x"


def test_s3_publication_reports_payload_bytes_and_each_copied_object() -> None:
    spec = make_spec()
    client = FakeS3Client()
    committed(client, spec.job_id)
    progress = RecordingProgress()

    publish(client, spec, progress)

    assert progress.total_bytes == 9
    assert progress.transferred_bytes == 9
    assert progress.events == ["started", "object", "object"]


def test_s3_publication_copies_only_its_own_step_when_another_shares_its_prefix() -> None:
    spec = make_spec()
    client = FakeS3Client()
    committed(client, spec.job_id, step="10")
    committed(client, spec.job_id, step="100", files={"weights.bin": b"hundred"})

    publish(client, spec, step=10)

    published = sorted(key for bucket, key in client.objects if key.startswith("published/"))
    assert published == [
        "published/model/.labs-manifest.json",
        "published/model/.publication_complete",
        "published/model/config.json",
        "published/model/weights.bin",
    ]


class ListingRecorder(FakeS3Client):
    def __init__(self, objects: dict[tuple[str, str], bytes] | None = None) -> None:
        super().__init__(objects)
        self.listings: list[dict[str, object]] = []

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        self.listings.append(kwargs)
        return super().list_objects_v2(**kwargs)


def test_an_s3_output_is_taken_by_any_object_under_its_prefix_found_in_one_key() -> None:
    client = ListingRecorder({("bucket", "published/model/.manifest.json"): b"{}"})

    assert make_store(client).output_taken(make_spec()) is True
    assert client.listings == [{"Bucket": "bucket", "Prefix": "published/model/", "MaxKeys": 1}]


def test_an_s3_output_whose_name_only_prefixes_another_is_free() -> None:
    client = ListingRecorder({("bucket", "published/model-2/weights.bin"): b"w"})

    assert make_store(client).output_taken(make_spec()) is False


def test_an_s3_output_outside_the_published_prefix_is_refused_when_checked() -> None:
    with pytest.raises(ValueError, match="outside configured published prefix"):
        make_store(FakeS3Client()).output_taken(make_spec(output={"uri": "s3:bucket/private/model"}))

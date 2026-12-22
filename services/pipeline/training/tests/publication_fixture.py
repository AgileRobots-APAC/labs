from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from lerobot_fixture import HYPERPARAMS
from pipeline_artifacts.manifest import CheckpointDetails, CheckpointManifest, ManifestFile, Producer, serialize_files

from training.domain.models import JobRecord, JobState, StoredDatasetRef


class AbandonPublication(Exception):
    pass


@dataclass
class RecordingProgress:
    abandon_after_objects: int | None = None
    total_bytes: int | None = None
    transferred_bytes: int = 0
    objects_copied: int = 0
    events: list[str] = field(default_factory=list)

    def started(self, total_bytes: int) -> None:
        self.total_bytes = total_bytes
        self.events.append("started")

    def transferred(self, byte_count: int) -> None:
        self.transferred_bytes += byte_count

    def object_copied(self) -> None:
        self.objects_copied += 1
        self.events.append("object")
        if self.objects_copied == self.abandon_after_objects:
            raise AbandonPublication("deadline exceeded")


def payload_files(files: dict[str, bytes]) -> tuple[ManifestFile, ...]:
    return tuple(
        ManifestFile(path=path, size=len(content), sha256=hashlib.sha256(content).hexdigest())
        for path, content in sorted(files.items())
    )


def checkpoint_manifest_of(job_id: str, files: dict[str, bytes], step: int = 10) -> CheckpointManifest:
    return CheckpointManifest(
        manifest_version=1,
        producer=Producer(service="training", version="test-sha"),
        files=payload_files(files),
        checkpoint=CheckpointDetails(
            job_id=job_id,
            recipe_id="gr00t",
            policy_family="gr00t",
            step=step,
            dataset_manifest_digest="sha256:" + "d" * 64,
            policy_interface_digest="sha256:" + "e" * 64,
            checkpoint_schema=1,
            trainer_version="lerobot==0.6.0",
            image_digest="sha256:" + "a" * 64,
        ),
    )


def inventory_of(files: dict[str, bytes]) -> bytes:
    return serialize_files(payload_files(files))


PUBLISHED_DATASET = StoredDatasetRef(uri="local:pick", manifest_digest="sha256:" + "d" * 64)
_CREATED = datetime(2026, 10, 1, tzinfo=UTC)


def published_record(
    index: int,
    state: JobState = JobState.SUCCEEDED,
    output_digest: str = "sha256:" + "0" * 64,
    base_checkpoint: str | None = None,
) -> JobRecord:
    output = f"local:output-{index}"
    return JobRecord.model_validate(
        {
            "spec": {
                "job_id": f"job-{index:032x}",
                "recipe_id": "gr00t",
                "backend": "local",
                "dataset": PUBLISHED_DATASET.model_dump(),
                "base_checkpoint": {"uri": base_checkpoint} if base_checkpoint else None,
                "output": {"uri": output},
                "hyperparams": HYPERPARAMS,
                "contract": {"content": {}, "digest": "sha256:contract"},
                "image_digest": "sha256:" + "a" * 64,
                "trainer_version": "lerobot==0.7.0",
                "policy_interface_digest": "sha256:" + "e" * 64,
            },
            "state": state,
            "owner": "operator",
            "rendered_argv": ["lerobot-train"],
            "service_sha": "test-sha",
            "created_at": _CREATED + timedelta(hours=index),
            "updated_at": _CREATED + timedelta(hours=index, minutes=30),
            "output": {"uri": output, "manifest_digest": output_digest} if state is JobState.SUCCEEDED else None,
        }
    )

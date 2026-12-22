from __future__ import annotations

from pathlib import Path

from pipeline_artifacts.manifest import (
    MANIFEST_FILENAME,
    CheckpointDetails,
    CheckpointManifest,
    ManifestFile,
    Producer,
    serialize_manifest,
)

DATASET_DIGEST = "sha256:" + "d" * 64
INTERFACE_DIGEST = "sha256:" + "a" * 64


def checkpoint_manifest(
    *, policy_family: str = "gr00t", interface_digest: str = INTERFACE_DIGEST, step: int = 1000
) -> CheckpointManifest:
    return CheckpointManifest(
        manifest_version=1,
        producer=Producer(service="training", version="abc123"),
        files=(ManifestFile(path="pretrained_model/model.safetensors", size=1, sha256="0" * 64),),
        checkpoint=CheckpointDetails(
            job_id="job-1",
            recipe_id=policy_family,
            policy_family=policy_family,
            step=step,
            dataset_manifest_digest=DATASET_DIGEST,
            policy_interface_digest=interface_digest,
            checkpoint_schema=1,
            trainer_version="lerobot-0.6.0",
            image_digest="sha256:" + "e" * 64,
        ),
    )


def publish(directory: Path, manifest: CheckpointManifest | None = None, *, complete: bool = True) -> Path:
    """Lays a published output out as training's local publication leaves it."""
    (directory / "pretrained_model").mkdir(parents=True)
    (directory / "pretrained_model" / "model.safetensors").write_bytes(b"x")
    (directory / MANIFEST_FILENAME).write_bytes(serialize_manifest(manifest or checkpoint_manifest()))
    if complete:
        (directory / ".publication_complete").write_bytes(b"")
    return directory

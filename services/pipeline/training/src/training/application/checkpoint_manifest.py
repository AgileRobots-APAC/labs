"""The manifest a published checkpoint carries, linking it to its job, dataset content and policy interface"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from pipeline_artifacts.manifest import (
    CheckpointDetails,
    CheckpointManifest,
    ManifestFile,
    Producer,
    manifest_digest,
    parse_files,
    parse_manifest,
)
from pipeline_artifacts.manifest_verification import manifest_file_violations

from training.application.errors import PublicationDestinationOwned
from training.domain.models import CHECKPOINT_COMPLETE, CHECKPOINT_FILES, JobRecord

# lerobot's checkpoint layout (pretrained_model/ plus training_state/); bump when a recipe changes it
CHECKPOINT_SCHEMA = 1
_IMAGE_DIGEST = re.compile(r"(?:^|@)(sha256:[0-9a-f]{64})$")


def checkpoint_manifest(record: JobRecord, step: int, files: Sequence[ManifestFile]) -> CheckpointManifest:
    spec = record.spec
    dataset_digest = spec.dataset.manifest_digest
    if dataset_digest is None or spec.policy_interface_digest is None:
        raise ValueError(f"job {spec.job_id} has no dataset manifest digest to link its checkpoint to")
    image = _IMAGE_DIGEST.search(spec.image_digest)
    if image is None:
        raise ValueError(f"image {spec.image_digest} is not pinned by digest")
    return CheckpointManifest(
        manifest_version=1,
        producer=Producer(service="training", version=record.service_sha),
        files=tuple(files),
        checkpoint=CheckpointDetails(
            job_id=spec.job_id,
            recipe_id=spec.recipe_id,
            # the inference policy type; recipe ids equal it for every LeRobot recipe
            policy_family=spec.recipe_id,
            step=step,
            dataset_manifest_digest=dataset_digest,
            policy_interface_digest=spec.policy_interface_digest,
            checkpoint_schema=CHECKPOINT_SCHEMA,
            trainer_version=spec.trainer_version,
            image_digest=image.group(1),
        ),
    )


def verified_checkpoint_files(raw: bytes | None, sizes: Mapping[str, int], location: str) -> tuple[ManifestFile, ...]:
    """The trainer's inventory, refused unless every stored payload file is listed at its size"""
    if raw is None:
        raise FileNotFoundError(f"checkpoint {location} has no {CHECKPOINT_FILES}; its trainer image predates it")
    files = parse_files(raw)
    listed = {file.path for file in files}
    violations = manifest_file_violations(files, sizes)
    violations += [
        f"{path}: not in the inventory"
        for path in sorted(sizes)
        if path not in listed and path not in {CHECKPOINT_FILES, CHECKPOINT_COMPLETE}
    ]
    if violations:
        raise ValueError(f"checkpoint {location} does not match its inventory: {'; '.join(violations)}")
    return files


def refuse_foreign_claim(destination: str, claimed: bytes, manifest: CheckpointManifest) -> None:
    existing = parse_manifest(claimed)
    if manifest_digest(existing) != manifest_digest(manifest):
        owner = existing.checkpoint.job_id if isinstance(existing, CheckpointManifest) else "a dataset"
        raise PublicationDestinationOwned(destination, owner)

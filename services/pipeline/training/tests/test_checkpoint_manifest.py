from __future__ import annotations

from datetime import UTC, datetime

import pytest
from lerobot_fixture import HYPERPARAMS
from manifest_fixture import dataset_manifest
from pipeline_artifacts.manifest import CheckpointManifest, ManifestFile, serialize_files, serialize_manifest

from training.application.checkpoint_manifest import (
    checkpoint_manifest,
    refuse_foreign_claim,
    verified_checkpoint_files,
)
from training.application.errors import PublicationDestinationOwned
from training.domain.models import CHECKPOINT_COMPLETE, CHECKPOINT_FILES, JobRecord

DATASET_DIGEST = "sha256:" + "d" * 64
INTERFACE_DIGEST = "sha256:" + "e" * 64
IMAGE_DIGEST = "sha256:" + "a" * 64
FILES = (ManifestFile(path="pretrained_model/model.safetensors", size=4, sha256="b" * 64),)


def record(**spec_updates: object) -> JobRecord:
    spec: dict[str, object] = {
        "job_id": "job-1",
        "recipe_id": "gr00t",
        "backend": "local",
        "dataset": {"type": "stored", "uri": "local:boxes", "manifest_digest": DATASET_DIGEST},
        "output": {"uri": "local:final"},
        "hyperparams": HYPERPARAMS,
        "contract": {"content": {}, "digest": "sha256:" + "c" * 64},
        "policy_interface_digest": INTERFACE_DIGEST,
        "image_digest": IMAGE_DIGEST,
        "trainer_version": "lerobot==0.7.0",
    }
    return JobRecord.model_validate(
        {
            "spec": spec | spec_updates,
            "state": "PUBLISHING",
            "owner": "operator",
            "rendered_argv": ["lerobot-train"],
            "service_sha": "0e210a9",
            "created_at": datetime(2026, 10, 1, tzinfo=UTC),
        }
    )


def test_a_checkpoint_manifest_links_the_job_its_dataset_and_its_interface() -> None:
    manifest = checkpoint_manifest(record(), 10, FILES)

    assert manifest.files == FILES
    assert (manifest.producer.service, manifest.producer.version) == ("training", "0e210a9")
    details = manifest.checkpoint
    assert (details.job_id, details.recipe_id, details.policy_family, details.step) == ("job-1", "gr00t", "gr00t", 10)
    assert details.dataset_manifest_digest == DATASET_DIGEST
    assert details.policy_interface_digest == INTERFACE_DIGEST
    assert (details.trainer_version, details.image_digest) == ("lerobot==0.7.0", IMAGE_DIGEST)


def test_an_image_pinned_by_repository_digest_records_the_digest() -> None:
    manifest = checkpoint_manifest(record(image_digest=f"123.dkr.ecr/labs@{IMAGE_DIGEST}"), 10, FILES)

    assert manifest.checkpoint.image_digest == IMAGE_DIGEST


def test_an_image_tag_is_refused_because_it_does_not_pin_what_ran() -> None:
    with pytest.raises(ValueError, match="labs-lerobot-train:local is not pinned by digest"):
        checkpoint_manifest(record(image_digest="labs-lerobot-train:local"), 10, FILES)


def test_an_inventory_matching_the_stored_payload_is_returned_ignoring_its_bookkeeping() -> None:
    sizes = {"pretrained_model/model.safetensors": 4, CHECKPOINT_FILES: 90, CHECKPOINT_COMPLETE: 0}

    assert verified_checkpoint_files(serialize_files(FILES), sizes, "run/10") == FILES


def test_a_checkpoint_without_an_inventory_is_refused() -> None:
    with pytest.raises(FileNotFoundError, match=f"run/10 has no {CHECKPOINT_FILES}"):
        verified_checkpoint_files(None, {"pretrained_model/model.safetensors": 4}, "run/10")


@pytest.mark.parametrize(
    ("sizes", "violation"),
    [
        ({}, "pretrained_model/model.safetensors: missing"),
        ({"pretrained_model/model.safetensors": 5}, "manifest size 4, found 5"),
        ({"pretrained_model/model.safetensors": 4, "extra.bin": 1}, "extra.bin: not in the inventory"),
    ],
)
def test_a_stored_payload_that_drifted_from_its_inventory_is_refused(sizes: dict[str, int], violation: str) -> None:
    with pytest.raises(ValueError, match=violation):
        verified_checkpoint_files(serialize_files(FILES), sizes, "run/10")


def manifest_of(job_id: str = "job-1") -> CheckpointManifest:
    return checkpoint_manifest(record(job_id=job_id), 10, FILES)


def test_a_claim_under_the_same_manifest_belongs_to_this_publication() -> None:
    refuse_foreign_claim("local:final", serialize_manifest(manifest_of()), manifest_of())


def test_a_claim_under_another_checkpoint_manifest_names_its_job() -> None:
    with pytest.raises(PublicationDestinationOwned, match="destination owned by job-2: local:final"):
        refuse_foreign_claim("local:final", serialize_manifest(manifest_of("job-2")), manifest_of())


def test_a_claim_under_a_dataset_manifest_is_owned_by_that_dataset() -> None:
    with pytest.raises(PublicationDestinationOwned, match="destination owned by a dataset"):
        refuse_foreign_claim("local:final", serialize_manifest(dataset_manifest()), manifest_of())

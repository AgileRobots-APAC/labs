from __future__ import annotations

import pytest
from manifest_fixture import CONTRACT, CONTRACT_CONTENT, PAYLOAD, dataset_manifest
from pipeline_artifacts.manifest import (
    MANIFEST_FILENAME,
    STAGE_COMPLETE_MARKER,
    content_digest,
    manifest_digest,
    serialize_manifest,
)
from pipeline_configs import policy_interface_digest

from training.application.dataset_manifest import verified_dataset
from training.application.errors import PreflightError

COMPLETE = {path: len(content) for path, content in PAYLOAD.items()} | {MANIFEST_FILENAME: 1, STAGE_COMPLETE_MARKER: 0}


def test_a_matching_inventory_pins_the_manifest_contract_and_interface() -> None:
    manifest = dataset_manifest()

    verified = verified_dataset("local:boxes", serialize_manifest(manifest), COMPLETE)

    assert verified.manifest_digest == manifest_digest(manifest)
    assert verified.contract.content == CONTRACT_CONTENT
    assert verified.contract.digest == content_digest(CONTRACT_CONTENT)
    assert verified.policy_interface_digest == policy_interface_digest(CONTRACT)


def test_a_dataset_without_a_manifest_is_refused_naming_the_import_task() -> None:
    with pytest.raises(PreflightError, match=r"local:boxes has no \.labs-manifest\.json.*task dataset-import"):
        verified_dataset("local:boxes", None, COMPLETE)


def test_a_dataset_without_its_completion_marker_is_refused() -> None:
    sizes = {path: size for path, size in COMPLETE.items() if path != STAGE_COMPLETE_MARKER}

    with pytest.raises(PreflightError, match=r"no \.stage_complete"):
        verified_dataset("local:boxes", serialize_manifest(dataset_manifest()), sizes)


def test_missing_and_extra_files_are_refused_naming_each_path() -> None:
    sizes = dict(COMPLETE)
    del sizes["data/chunk-000/file-000.parquet"]
    sizes["videos/observation.images.head/chunk-000/file-001.mp4"] = 7

    with pytest.raises(PreflightError) as refused:
        verified_dataset("local:boxes", serialize_manifest(dataset_manifest()), sizes)

    assert "data/chunk-000/file-000.parquet: missing" in str(refused.value)
    assert "videos/observation.images.head/chunk-000/file-001.mp4: not in the manifest" in str(refused.value)


def test_an_unparseable_manifest_is_a_preflight_error() -> None:
    with pytest.raises(PreflightError, match=r"local:boxes: invalid \.labs-manifest\.json"):
        verified_dataset("local:boxes", b"{}", COMPLETE)

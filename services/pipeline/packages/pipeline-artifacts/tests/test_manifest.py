from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest
from pydantic import ValidationError

from pipeline_artifacts.manifest import (
    CheckpointManifest,
    DatasetManifest,
    ManifestFile,
    content_digest,
    manifest_digest,
    parse_files,
    parse_manifest,
    serialize_files,
    serialize_manifest,
)

CONTRACT_CONTENT: dict[str, Any] = {"version": 1, "policy": {"control_rate_hz": 30.0}, "cameras": []}
DIGEST_A = "sha256:" + "a" * 64


def _files(*paths: str) -> list[dict[str, Any]]:
    return [{"path": path, "size": 10, "sha256": hashlib.sha256(path.encode()).hexdigest()} for path in paths]


def _dataset_payload(**overrides: object) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "manifest_version": 1,
        "kind": "dataset",
        "producer": {"service": "dataset-builder", "version": "0e210a9"},
        "files": _files("meta/info.json", "data/chunk-000/file-000.parquet"),
        "dataset": {
            "format": "lerobot",
            "codebase_version": "v3.0",
            "fps": 30,
            "episodes": [{"index": 0, "task": "pick", "length": 120}, {"index": 1, "task": "place", "length": 90}],
            "source_episode_ids": ["ep-7", "ep-9"],
            "policy_contract": {
                "policy_type": "gr00t",
                "content": CONTRACT_CONTENT,
                "digest": content_digest(CONTRACT_CONTENT),
            },
        },
    }
    return payload | overrides


def test_producer_source_defaults_to_none_for_a_direct_producer() -> None:
    manifest = DatasetManifest.model_validate(_dataset_payload())

    assert manifest.producer.source is None


def test_producer_source_is_recorded_for_an_imported_dataset() -> None:
    producer = {"service": "dataset-import", "version": "0e210a9", "source": "hf:org/repo@main"}

    manifest = DatasetManifest.model_validate(_dataset_payload(producer=producer))

    assert manifest.producer.source == "hf:org/repo@main"


def _checkpoint_payload(**overrides: object) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "manifest_version": 1,
        "kind": "checkpoint",
        "producer": {"service": "training", "version": "0e210a9"},
        "files": _files("pretrained_model/model.safetensors", "pretrained_model/config.json"),
        "checkpoint": {
            "job_id": "job-1",
            "recipe_id": "gr00t",
            "policy_family": "gr00t",
            "step": 1000,
            "dataset_manifest_digest": DIGEST_A,
            "policy_interface_digest": "sha256:" + "b" * 64,
            "checkpoint_schema": 1,
            "trainer_version": "lerobot==0.6.0",
            "image_digest": "sha256:" + "c" * 64,
        },
    }
    return payload | overrides


@pytest.mark.parametrize(
    ("payload", "expected_type"),
    [(_dataset_payload(), DatasetManifest), (_checkpoint_payload(), CheckpointManifest)],
)
def test_manifest_round_trips_through_its_serialized_form(payload: dict[str, Any], expected_type: type) -> None:
    manifest = parse_manifest(json.dumps(payload).encode())

    reparsed = parse_manifest(serialize_manifest(manifest))

    assert isinstance(reparsed, expected_type)
    assert reparsed == manifest
    assert manifest_digest(reparsed) == manifest_digest(manifest)


def test_digest_is_the_sha256_of_the_canonical_serialized_json() -> None:
    manifest = parse_manifest(json.dumps(_dataset_payload()).encode())

    canonical = serialize_manifest(manifest).removesuffix(b"\n")

    assert manifest_digest(manifest) == f"sha256:{hashlib.sha256(canonical).hexdigest()}"


def test_digest_ignores_stored_key_order_whitespace_and_file_listing_order() -> None:
    payload = _dataset_payload()
    reordered = dict(reversed(payload.items())) | {"files": list(reversed(payload["files"]))}

    compact = parse_manifest(json.dumps(payload, separators=(",", ":")).encode())
    pretty = parse_manifest(json.dumps(reordered, indent=4).encode())

    assert manifest_digest(compact) == manifest_digest(pretty)


def test_digest_changes_when_any_file_content_changes() -> None:
    payload = _dataset_payload()
    tampered = payload | {"files": [payload["files"][0] | {"sha256": "0" * 64}, *payload["files"][1:]]}

    assert manifest_digest(parse_manifest(json.dumps(payload).encode())) != manifest_digest(
        parse_manifest(json.dumps(tampered).encode())
    )


def test_kind_requires_its_own_section() -> None:
    payload = _dataset_payload()
    del payload["dataset"]

    with pytest.raises(ValidationError):
        DatasetManifest.model_validate(payload)
    with pytest.raises(ValidationError):
        parse_manifest(json.dumps(_dataset_payload(kind="checkpoint")).encode())


def test_unsupported_manifest_version_is_rejected() -> None:
    with pytest.raises(ValidationError):
        parse_manifest(json.dumps(_checkpoint_payload(manifest_version=2)).encode())


def test_malformed_json_is_rejected() -> None:
    with pytest.raises(ValidationError):
        parse_manifest(b"{not json")


@pytest.mark.parametrize(
    "path",
    [".labs-manifest.json", ".stage_complete", ".publication_complete", "/abs/file", "a/../b", "a//b", "./a", ""],
)
def test_file_inventory_rejects_unsafe_paths_and_manifest_bookkeeping(path: str) -> None:
    with pytest.raises(ValidationError):
        DatasetManifest.model_validate(_dataset_payload(files=_files("meta/info.json", path)))


def test_file_inventory_rejects_duplicate_paths() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        DatasetManifest.model_validate(_dataset_payload(files=_files("meta/info.json", "meta/info.json")))


def test_file_sha256_must_be_lowercase_hex() -> None:
    files = [{"path": "meta/info.json", "size": 1, "sha256": "A" * 64}]

    with pytest.raises(ValidationError):
        DatasetManifest.model_validate(_dataset_payload(files=files))


def test_frozen_contract_digest_must_match_its_content() -> None:
    payload = _dataset_payload()
    payload["dataset"]["policy_contract"]["digest"] = DIGEST_A

    with pytest.raises(ValidationError, match="digest"):
        DatasetManifest.model_validate(payload)


def test_content_digest_matches_the_training_contract_digest_encoding() -> None:
    canonical = json.dumps(CONTRACT_CONTENT, sort_keys=True, separators=(",", ":")).encode()

    assert content_digest(CONTRACT_CONTENT) == f"sha256:{hashlib.sha256(canonical).hexdigest()}"


def test_an_unknown_dataset_format_is_rejected() -> None:
    payload = _dataset_payload()
    payload["dataset"]["format"] = "rlds"

    with pytest.raises(ValidationError, match="format"):
        DatasetManifest.model_validate(payload)


def test_dataset_episode_indices_must_be_unique() -> None:
    payload = _dataset_payload()
    payload["dataset"]["episodes"] = [{"index": 0, "task": "a", "length": 1}, {"index": 0, "task": "b", "length": 1}]

    with pytest.raises(ValidationError, match="episode"):
        DatasetManifest.model_validate(payload)


def test_a_bare_file_list_round_trips_through_its_serialization() -> None:
    files = tuple(ManifestFile.model_validate(file) for file in _files("weights.bin", "config.json"))

    assert parse_files(serialize_files(files)) == files

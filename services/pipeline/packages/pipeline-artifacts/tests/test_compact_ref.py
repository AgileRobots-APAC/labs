from __future__ import annotations

import pytest
from pydantic import ValidationError

from pipeline_artifacts.manifest import CheckpointManifest, manifest_digest
from pipeline_artifacts.refs import CompactRef

HEX = "d" * 64


def _checkpoint_manifest() -> CheckpointManifest:
    return CheckpointManifest.model_validate(
        {
            "manifest_version": 1,
            "kind": "checkpoint",
            "producer": {"service": "training", "version": "0e210a9"},
            "files": [{"path": "model.safetensors", "size": 1, "sha256": "e" * 64}],
            "checkpoint": {
                "job_id": "job-1",
                "recipe_id": "pi05",
                "policy_family": "pi05",
                "step": 10,
                "dataset_manifest_digest": f"sha256:{HEX}",
                "policy_interface_digest": f"sha256:{HEX}",
                "checkpoint_schema": 1,
                "trainer_version": "lerobot==0.6.0",
                "image_digest": f"sha256:{HEX}",
            },
        }
    )


def test_ref_for_a_manifest_takes_its_kind_and_digest() -> None:
    manifest = _checkpoint_manifest()

    ref = CompactRef.for_manifest("s3:bucket/published/pi05/run", manifest)

    assert ref == CompactRef(
        kind="checkpoint", uri="s3:bucket/published/pi05/run", manifest_digest=manifest_digest(manifest)
    )


def test_rendered_ref_pins_the_digest_after_the_uri() -> None:
    ref = CompactRef(kind="dataset", uri="local:lerobot/pick", manifest_digest=f"sha256:{HEX}")

    assert ref.render() == f"local:lerobot/pick@sha256:{HEX}"
    assert CompactRef.parse(ref.render(), kind="dataset") == ref


def test_structured_wire_format_round_trips() -> None:
    ref = CompactRef(kind="checkpoint", uri="s3:bucket/run", manifest_digest=f"sha256:{HEX}")

    assert ref.model_dump(mode="json") == {
        "kind": "checkpoint",
        "uri": "s3:bucket/run",
        "manifest_digest": f"sha256:{HEX}",
    }
    assert CompactRef.model_validate(ref.model_dump(mode="json")) == ref


@pytest.mark.parametrize("legacy", ["local:gr00t/run", "s3:bucket/published/run", "gr00t/run"])
def test_legacy_scheme_value_ref_parses_without_a_digest(legacy: str) -> None:
    ref = CompactRef.parse(legacy, kind="checkpoint")

    assert ref == CompactRef(kind="checkpoint", uri=legacy, manifest_digest=None)
    assert ref.render() == legacy


def test_legacy_structured_record_without_digest_is_read() -> None:
    assert CompactRef.model_validate({"kind": "dataset", "uri": "local:pick"}).manifest_digest is None


def test_hub_subdirectory_separator_is_not_mistaken_for_a_digest() -> None:
    legacy = CompactRef.parse("hub:org/model@checkpoints/1000", kind="checkpoint")
    pinned = CompactRef.parse(f"hub:org/model@checkpoints/1000@sha256:{HEX}", kind="checkpoint")

    assert legacy.uri == "hub:org/model@checkpoints/1000"
    assert legacy.manifest_digest is None
    assert pinned.uri == "hub:org/model@checkpoints/1000"
    assert pinned.manifest_digest == f"sha256:{HEX}"


@pytest.mark.parametrize("text", ["local:run@sha256:abc", f"local:run@sha256:{'D' * 64}", f"@sha256:{HEX}"])
def test_malformed_pinned_ref_is_rejected_rather_than_read_as_a_uri(text: str) -> None:
    with pytest.raises(ValueError, match="ref"):
        CompactRef.parse(text, kind="dataset")


@pytest.mark.parametrize("uri", ["s3:", ":value", f"local:run@sha256:{HEX}"])
def test_invalid_uri_is_rejected(uri: str) -> None:
    with pytest.raises(ValidationError):
        CompactRef(kind="dataset", uri=uri, manifest_digest=None)

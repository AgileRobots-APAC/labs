from __future__ import annotations

import pytest
from checkpoint_fixture import INTERFACE_DIGEST, checkpoint_manifest, publish
from pipeline_configs import POLICY_INTERFACE_SUMMARY

from policies.checkpoint_manifests import (
    CheckpointIncompatibleError,
    CheckpointManifestError,
    CheckpointRefError,
    published_manifest,
    refuse_incompatible,
)

OTHER_DIGEST = "sha256:" + "b" * 64


def test_a_legacy_checkpoint_has_no_published_manifest(tmp_path) -> None:
    (tmp_path / "run" / "checkpoints" / "001000").mkdir(parents=True)

    assert published_manifest(tmp_path, "run/checkpoints/001000") is None


def test_the_manifest_is_found_from_a_path_inside_the_published_output(tmp_path) -> None:
    manifest = checkpoint_manifest()
    publish(tmp_path / "team" / "pick", manifest)

    assert published_manifest(tmp_path, "team/pick") == manifest
    assert published_manifest(tmp_path, "team/pick/pretrained_model") == manifest


def test_a_manifest_above_the_staging_root_is_not_this_checkpoints(tmp_path) -> None:
    publish(tmp_path)
    (tmp_path / "gr00t" / "legacy").mkdir(parents=True)

    assert published_manifest(tmp_path / "gr00t", "legacy") is None


@pytest.mark.parametrize("escape", ["../pi05/pick", "gr00t/../../pi05/pick", "ABSOLUTE"])
def test_a_ref_resolving_outside_the_staging_root_is_refused(tmp_path, escape: str) -> None:
    publish(tmp_path / "pi05" / "pick", checkpoint_manifest(policy_family="pi05"))
    (tmp_path / "gr00t").mkdir()
    ref = str(tmp_path / "pi05" / "pick") if escape == "ABSOLUTE" else escape

    with pytest.raises(CheckpointRefError, match="outside"):
        published_manifest(tmp_path / "gr00t", ref)


def test_the_staging_root_itself_is_not_a_checkpoint(tmp_path) -> None:
    with pytest.raises(CheckpointRefError, match="outside"):
        published_manifest(tmp_path, ".")


def test_an_output_still_publishing_is_refused(tmp_path) -> None:
    publish(tmp_path / "pick", complete=False)

    with pytest.raises(CheckpointManifestError, match="not completely published"):
        published_manifest(tmp_path, "pick")


def test_an_unreadable_manifest_is_refused_rather_than_treated_as_legacy(tmp_path) -> None:
    (publish(tmp_path / "pick") / ".labs-manifest.json").write_text("{}")

    with pytest.raises(CheckpointManifestError, match="unreadable"):
        published_manifest(tmp_path, "pick")


def test_a_matching_checkpoint_is_accepted() -> None:
    refuse_incompatible(checkpoint_manifest(), "gr00t", INTERFACE_DIGEST, allow_contract_mismatch=False)


def test_an_interface_mismatch_is_refused_naming_both_digests() -> None:
    with pytest.raises(CheckpointIncompatibleError) as refused:
        refuse_incompatible(checkpoint_manifest(), "gr00t", OTHER_DIGEST, allow_contract_mismatch=False)

    message = str(refused.value)
    assert "another interface than config_contract_gr00t.yml" in message
    assert POLICY_INTERFACE_SUMMARY in message
    assert "Compare job job-1's training contract" in message
    assert INTERFACE_DIGEST in message
    assert OTHER_DIGEST in message
    assert "trained for" not in message


def test_the_operator_can_override_an_interface_mismatch() -> None:
    refuse_incompatible(checkpoint_manifest(), "gr00t", OTHER_DIGEST, allow_contract_mismatch=True)


def test_a_family_mismatch_is_refused_even_with_the_override() -> None:
    with pytest.raises(CheckpointIncompatibleError, match=r"trained for 'pi05', not 'gr00t'"):
        refuse_incompatible(
            checkpoint_manifest(policy_family="pi05"), "gr00t", INTERFACE_DIGEST, allow_contract_mismatch=True
        )


def test_a_refusal_names_every_differing_field() -> None:
    with pytest.raises(CheckpointIncompatibleError) as refused:
        refuse_incompatible(
            checkpoint_manifest(policy_family="pi05"), "gr00t", OTHER_DIGEST, allow_contract_mismatch=False
        )

    assert [mismatch.field for mismatch in refused.value.mismatches] == ["policy_family", "policy_interface_digest"]

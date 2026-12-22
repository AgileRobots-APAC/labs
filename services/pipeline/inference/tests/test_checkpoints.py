"""Checkpoint staging resolver: relative refs, existence asserts, hub layout.

The resolver is the engine's staging seam; the contract that matters here is that
it *only ever returns paths relative to* ``checkpoints_dir`` (never engine-absolute)
and pins a stable on-disk layout for hub downloads. ``hub:`` download is stubbed —
the point under test is the ref/layout math and the already-installed short-circuit,
not huggingface_hub itself.
"""

from __future__ import annotations

import os
import tarfile

import pytest
from checkpoint_fixture import DATASET_DIGEST, checkpoint_manifest, publish
from pipeline_artifacts.manifest import manifest_digest

from policies.checkpoints import list_local_checkpoints, resolve_checkpoint, staged_relative_ref


def test_local_returns_relative_ref_unchanged(tmp_path) -> None:
    """A present ``local:`` ref is returned verbatim (relative to the shared store)."""
    (tmp_path / "policies" / "my_ckpt").mkdir(parents=True)
    assert resolve_checkpoint("local:policies/my_ckpt", str(tmp_path)) == "policies/my_ckpt"


def test_bare_ref_is_treated_as_local(tmp_path) -> None:
    """A ref with no ``scheme:`` prefix resolves as local."""
    (tmp_path / "bare").mkdir()
    assert resolve_checkpoint("bare", str(tmp_path)) == "bare"


def test_local_file_checkpoint_resolves(tmp_path) -> None:
    """A present ``local:`` ref that is a file, not a dir, still resolves."""
    (tmp_path / "model.safetensors").write_bytes(b"x")
    assert resolve_checkpoint("local:model.safetensors", str(tmp_path)) == "model.safetensors"


def test_local_tar_checkpoint_resolves_to_its_extracted_dir(tmp_path) -> None:
    """A tar archive stages into the sibling dir the sidecar loads, and lists only as that dir."""
    payload = tmp_path / "weights.bin"
    payload.write_bytes(b"weights")
    with tarfile.open(tmp_path / "model.tar", "w") as archive:
        archive.add(payload, arcname="weights.bin")
    payload.unlink()

    assert [(c.relative_ref, c.staged) for c in list_local_checkpoints(str(tmp_path))] == [("model.tar", False)]
    assert resolve_checkpoint("local:model.tar", str(tmp_path)) == "model"
    assert staged_relative_ref("local:model.tar", str(tmp_path)) == "model"
    assert [(c.relative_ref, c.staged) for c in list_local_checkpoints(str(tmp_path))] == [("model", True)]


def test_an_archive_beside_an_unstaged_dir_of_its_name_still_lists(tmp_path) -> None:
    """A hand-extracted dir is not the archive's staging, so the archive is not hidden behind it."""
    (tmp_path / "model.tar").write_bytes(b"x")
    (tmp_path / "model").mkdir()

    refs = [(c.relative_ref, c.staged) for c in list_local_checkpoints(str(tmp_path))]

    assert refs == [("model", False), ("model.tar", False)]


def test_local_missing_raises(tmp_path) -> None:
    """A local ref that is not present in the shared store fails loudly, not silently."""
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint("local:not/here", str(tmp_path))


def test_unknown_scheme_raises(tmp_path) -> None:
    """Only explicit ``local``/``hub``/``s3`` schemes are accepted (no auto-detection)."""
    with pytest.raises(ValueError, match="Unknown checkpoint scheme"):
        resolve_checkpoint("gs:some/bucket", str(tmp_path))


def test_s3_refs_stage_with_the_installed_client(tmp_path, monkeypatch) -> None:
    """The ``[s3]`` extra is installed, so an ``s3:`` ref reaches S3 instead of failing on a missing boto3."""
    import boto3

    requested: list[str] = []

    class _Client:
        def list_objects_v2(self, **kwargs):
            requested.append(kwargs["Prefix"])
            return {"Contents": []}

    monkeypatch.setattr(boto3, "client", lambda _service: _Client())

    with pytest.raises(FileNotFoundError, match="no completion object"):
        resolve_checkpoint("s3:bucket/published/pick", str(tmp_path))
    assert requested == ["published/pick/"]


def test_hub_step_ref_layout_and_download(tmp_path, monkeypatch) -> None:
    """``hub:<repo>@checkpoints/<step>`` downloads into ``<slug>/`` and returns the subdir."""
    calls: dict[str, object] = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)
        # Materialise what the real download would create (non-empty, as the resolver requires).
        step_dir = os.path.join(kwargs["local_dir"], "checkpoints", "1000")
        os.makedirs(step_dir)
        open(os.path.join(step_dir, "model.safetensors"), "w").close()

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    rel = resolve_checkpoint("hub:org/model@checkpoints/1000", str(tmp_path))

    assert rel == "org__model/checkpoints/1000"
    assert calls["repo_id"] == "org/model"
    assert calls["allow_patterns"] == ["checkpoints/1000/*"]
    assert calls["local_dir"] == str(tmp_path / "org__model")


def test_hub_completed_stage_short_circuits(tmp_path, monkeypatch) -> None:
    """A completion marker means a prior stage finished; do not download again."""
    target = tmp_path / "org__model" / "checkpoints" / "1000"
    target.mkdir(parents=True)
    (target / "weights.bin").write_bytes(b"x")
    (target / ".stage_complete").write_text("ok\n")

    import huggingface_hub

    def fail_download(**kwargs):
        raise AssertionError("snapshot_download must not run when already installed")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail_download)

    rel = resolve_checkpoint("hub:org/model@checkpoints/1000", str(tmp_path))
    assert rel == "org__model/checkpoints/1000"


def test_hub_partial_dir_is_restaged(tmp_path, monkeypatch) -> None:
    """A non-empty target with no marker is a partial download; it must re-download."""
    target = tmp_path / "org__model" / "checkpoints" / "1000"
    target.mkdir(parents=True)
    (target / "weights.bin.incomplete").write_bytes(b"x")  # leftover from a killed pull

    downloaded = False

    def fake_snapshot_download(**kwargs):
        nonlocal downloaded
        downloaded = True
        open(os.path.join(target, "weights.bin"), "w").close()

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    rel = resolve_checkpoint("hub:org/model@checkpoints/1000", str(tmp_path))
    assert downloaded, "partial (unmarked) dir must trigger a re-download"
    assert (target / ".stage_complete").is_file()
    assert rel == "org__model/checkpoints/1000"


def test_hub_root_ref_layout(tmp_path, monkeypatch) -> None:
    """``hub:<repo>@root`` downloads the whole repo and returns the slug dir."""

    def fake_snapshot_download(**kwargs):
        assert kwargs["allow_patterns"] is None
        os.makedirs(kwargs["local_dir"], exist_ok=True)
        open(os.path.join(kwargs["local_dir"], "config.json"), "w").close()

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    rel = resolve_checkpoint("hub:org/model@root", str(tmp_path))
    assert rel == "org__model"


def test_staged_relative_ref_hub_completed(tmp_path) -> None:
    """A hub ref with a completion marker resolves off disk alone (restart-safe status)."""
    target = tmp_path / "org__model"
    target.mkdir()
    (target / ".stage_complete").write_text("ok\n")
    assert staged_relative_ref("hub:org/model@root", str(tmp_path)) == "org__model"


def test_staged_relative_ref_hub_partial_is_none(tmp_path) -> None:
    """A non-empty hub dir without the marker is a partial pull; it must not report staged."""
    target = tmp_path / "org__model"
    target.mkdir()
    (target / "weights.bin.incomplete").write_bytes(b"x")
    assert staged_relative_ref("hub:org/model@root", str(tmp_path)) is None


def test_staged_relative_ref_local_existence(tmp_path) -> None:
    """Local refs are staged by existence (no marker), matching resolve_checkpoint's contract."""
    (tmp_path / "my_ckpt").mkdir()
    assert staged_relative_ref("local:my_ckpt", str(tmp_path)) == "my_ckpt"
    assert staged_relative_ref("local:missing", str(tmp_path)) is None


def test_list_local_checkpoints_missing_root_is_empty(tmp_path) -> None:
    """A policy type with no staging root yet lists empty rather than failing."""
    assert list_local_checkpoints(str(tmp_path / "never_used")) == []


def test_list_local_checkpoints_discovery_rules(tmp_path) -> None:
    """Files, run dirs with steps, plain dirs are listed; dotfiles are not."""
    (tmp_path / "checkpoint-2026-03-24.tar").write_bytes(b"x")
    (tmp_path / "metadata.json").write_text("{}")
    (tmp_path / "run_a" / "checkpoints" / "060000").mkdir(parents=True)
    (tmp_path / "run_a" / "checkpoints" / "100000").mkdir(parents=True)
    (tmp_path / "plain_dir").mkdir()
    (tmp_path / ".stage_complete").write_text("ok\n")

    refs = [c.relative_ref for c in list_local_checkpoints(str(tmp_path))]

    assert refs == [
        "checkpoint-2026-03-24.tar",
        "plain_dir",
        "run_a/checkpoints/060000",
        "run_a/checkpoints/100000",
    ]


def test_list_local_checkpoints_staged_flag(tmp_path) -> None:
    """``staged`` mirrors the completion marker; a run dir's marker covers its steps."""
    (tmp_path / "hub_run" / "checkpoints" / "060000").mkdir(parents=True)
    (tmp_path / "hub_run" / ".stage_complete").write_text("ok\n")
    (tmp_path / "copied_run" / "checkpoints" / "060000").mkdir(parents=True)

    staged = {c.relative_ref: c.staged for c in list_local_checkpoints(str(tmp_path))}

    assert staged["hub_run/checkpoints/060000"] is True
    assert staged["copied_run/checkpoints/060000"] is False


def test_list_finds_nested_published_outputs_by_manifest(tmp_path) -> None:
    publish(tmp_path / "team" / "pick-v2")
    publish(tmp_path / "pick-v1")

    refs = [c.relative_ref for c in list_local_checkpoints(str(tmp_path))]

    assert refs == ["pick-v1", "team/pick-v2"]


def test_list_does_not_expand_a_published_output_into_its_contents(tmp_path) -> None:
    published = publish(tmp_path / "pick")
    (published / "checkpoints" / "001000").mkdir(parents=True)

    assert [c.relative_ref for c in list_local_checkpoints(str(tmp_path))] == ["pick"]


def test_list_counts_a_published_output_staged_only_with_its_completion_marker(tmp_path) -> None:
    publish(tmp_path / "done")
    publish(tmp_path / "publishing", complete=False)

    staged = {c.relative_ref: c.staged for c in list_local_checkpoints(str(tmp_path))}

    assert staged == {"done": True, "publishing": False}


def test_list_carries_provenance_from_the_manifest(tmp_path) -> None:
    manifest = checkpoint_manifest(step=4000)
    publish(tmp_path / "pick", manifest)

    [found] = list_local_checkpoints(str(tmp_path))

    assert found.provenance is not None
    assert found.provenance.job_id == "job-1"
    assert found.provenance.dataset_manifest_digest == DATASET_DIGEST
    assert found.provenance.step == 4000
    assert found.provenance.manifest_digest == manifest_digest(manifest)


def test_list_reports_an_unreadable_manifest_as_unstaged_without_provenance(tmp_path) -> None:
    (publish(tmp_path / "pick") / ".labs-manifest.json").write_text("{not json")

    [found] = list_local_checkpoints(str(tmp_path))

    assert (found.relative_ref, found.staged, found.provenance) == ("pick", False, None)


def test_list_legacy_entries_carry_no_provenance(tmp_path) -> None:
    (tmp_path / "plain_dir").mkdir()

    [found] = list_local_checkpoints(str(tmp_path))

    assert found.provenance is None


def test_a_staged_s3_publication_lists_with_provenance_and_passes_the_load_check(tmp_path, monkeypatch) -> None:
    import boto3
    from pipeline_artifacts.manifest import MANIFEST_FILENAME, serialize_manifest

    from policies.checkpoint_manifests import published_manifest

    manifest = checkpoint_manifest()
    objects = {
        "published/pick/pretrained_model/model.safetensors": b"x",
        f"published/pick/{MANIFEST_FILENAME}": serialize_manifest(manifest),
        "published/pick/.publication_complete": b"",
    }

    class _Client:
        def list_objects_v2(self, **kwargs):
            return {"Contents": [{"Key": key} for key in objects if key.startswith(kwargs["Prefix"])]}

        def download_file(self, _bucket, key, destination):
            with open(destination, "wb") as file:
                file.write(objects[key])

    monkeypatch.setattr(boto3, "client", lambda _service: _Client())

    relative_ref = resolve_checkpoint("s3:bucket/published/pick", str(tmp_path))
    [listed] = list_local_checkpoints(str(tmp_path))

    assert (listed.relative_ref, listed.staged) == (relative_ref, True)
    assert listed.provenance is not None
    assert listed.provenance.manifest_digest == manifest_digest(manifest)
    assert published_manifest(tmp_path, relative_ref) == manifest


def test_list_counts_a_pre_manifest_publication_as_staged(tmp_path) -> None:
    legacy = tmp_path / "pick-v0"
    (legacy / "pretrained_model").mkdir(parents=True)
    (legacy / ".publication.json").write_text("{}")
    (legacy / ".publication_complete").write_bytes(b"")

    assert [(c.relative_ref, c.staged) for c in list_local_checkpoints(str(tmp_path))] == [("pick-v0", True)]


def test_list_lists_the_checkpoints_in_a_container_rather_than_the_container(tmp_path) -> None:
    (tmp_path / "base-models" / "pi05-base").mkdir(parents=True)
    (tmp_path / "base-models" / "pi05-base" / ".stage_complete").write_bytes(b"")
    (tmp_path / "base-models" / "pi05-base" / "model.safetensors").write_bytes(b"x")
    (tmp_path / "base-models" / "pi05-base" / "nested").mkdir()
    publish(tmp_path / "base-models" / "tuned")

    found = [(c.relative_ref, c.staged) for c in list_local_checkpoints(str(tmp_path))]

    assert found == [("base-models/pi05-base", True), ("base-models/tuned", True)]


def test_list_omits_a_ref_the_load_would_refuse_as_outside_the_staging_root(tmp_path) -> None:
    publish(tmp_path / "pi05" / "pick")
    (tmp_path / "gr00t").mkdir()
    (tmp_path / "gr00t" / "linked").symlink_to(tmp_path / "pi05" / "pick")

    assert list_local_checkpoints(str(tmp_path / "gr00t")) == []

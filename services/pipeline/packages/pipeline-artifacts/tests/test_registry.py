from __future__ import annotations

import io
import os
import tarfile
from pathlib import Path

import pytest

from pipeline_artifacts import extracted_ref, hub_model_is_staged, resolve_artifact, stage_hub_model, staged_artifact


def test_local_ref_requires_existing_path(tmp_path: Path) -> None:
    (tmp_path / "ready").mkdir()

    assert resolve_artifact("local:ready", tmp_path) == "ready"
    assert resolve_artifact("ready", tmp_path) == "ready"
    with pytest.raises(FileNotFoundError, match="local checkpoint"):
        resolve_artifact("local:missing", tmp_path)


def _write_tar(path: Path, members: dict[str, bytes]) -> None:
    source = path.parent / f"{path.name}.src"
    with tarfile.open(path, "w") as archive:
        for name, content in members.items():
            file = source / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(content)
            archive.add(file, arcname=name)


def test_local_tar_ref_stages_into_its_stem_dir(tmp_path: Path) -> None:
    _write_tar(tmp_path / "model.tar", {"weights.bin": b"weights", "config.json": b"c", "license": b"l"})

    assert staged_artifact("local:model.tar", tmp_path) is None
    assert resolve_artifact("local:model.tar", tmp_path) == "model"

    assert (tmp_path / "model" / "weights.bin").read_bytes() == b"weights"
    assert (tmp_path / "model" / ".stage_complete").is_file()
    assert staged_artifact("local:model.tar", tmp_path) == "model"
    assert not [name for name in os.listdir(tmp_path) if name.endswith(".tmp")]


def test_only_a_tar_ref_names_an_archive() -> None:
    assert extracted_ref("model.tar") == "model"
    assert extracted_ref("model.chkpt") is None


def test_local_tar_ref_reuses_a_completed_extraction(tmp_path: Path) -> None:
    _write_tar(tmp_path / "model.tar", {"weights.bin": b"weights"})
    resolve_artifact("local:model.tar", tmp_path)
    (tmp_path / "model" / "weights.bin").write_bytes(b"untouched")

    assert resolve_artifact("local:model.tar", tmp_path) == "model"
    assert (tmp_path / "model" / "weights.bin").read_bytes() == b"untouched"


def test_local_tar_ref_never_overwrites_an_unstaged_dir_of_the_same_name(tmp_path: Path) -> None:
    _write_tar(tmp_path / "model.tar", {"weights.bin": b"weights"})
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "mine").write_bytes(b"keep")

    with pytest.raises(FileExistsError, match="not a staged extraction"):
        resolve_artifact("local:model.tar", tmp_path)
    assert (tmp_path / "model" / "mine").read_bytes() == b"keep"


def test_local_tar_ref_refuses_a_member_escaping_the_extraction_dir(tmp_path: Path) -> None:
    archive_path = tmp_path / "evil.tar"
    with tarfile.open(archive_path, "w") as archive:
        member = tarfile.TarInfo("../escaped")
        member.size = 1
        archive.addfile(member, io.BytesIO(b"x"))

    with pytest.raises(tarfile.FilterError):
        resolve_artifact("local:evil.tar", tmp_path)
    assert not (tmp_path / "escaped").exists()
    assert not (tmp_path / "evil").exists()


def test_hub_ref_downloads_to_stable_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}

    def fake_snapshot_download(**kwargs: object) -> None:
        calls.update(kwargs)
        target = Path(str(kwargs["local_dir"])) / "checkpoints" / "1000"
        target.mkdir(parents=True)
        (target / "model.safetensors").touch()

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    relative = resolve_artifact("hub:org/model@checkpoints/1000", tmp_path)

    assert relative == "org__model/checkpoints/1000"
    assert calls["repo_id"] == "org/model"
    assert calls["allow_patterns"] == ["checkpoints/1000/*"]
    assert calls["local_dir"] == str(tmp_path / "org__model")
    assert staged_artifact("hub:org/model@checkpoints/1000", tmp_path) == relative


def test_hub_complete_stage_skips_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "org__model"
    target.mkdir()
    (target / "model.safetensors").touch()
    (target / ".stage_complete").write_text("ok\n")

    def fail_download(**kwargs: object) -> None:
        raise AssertionError(f"unexpected download: {kwargs}")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fail_download)

    assert resolve_artifact("hub:org/model@root", tmp_path) == "org__model"


def test_unknown_scheme_lists_registry_entries(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="known: 'hub', 'local', 's3'"):
        resolve_artifact("unknown:artifact", tmp_path)


def test_stage_hub_model_pins_revision_and_records_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    revision = "a" * 40
    calls: dict[str, object] = {}

    def fake_snapshot_download(**kwargs: object) -> None:
        calls.update(kwargs)
        (Path(str(kwargs["local_dir"])) / "model.safetensors").touch()

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    destination = tmp_path / "base-models" / "model"

    assert stage_hub_model("org/model", revision, destination) == destination
    assert calls["revision"] == revision
    assert hub_model_is_staged(destination, "org/model", revision)
    assert not hub_model_is_staged(destination, "org/model", "b" * 40)


def test_stage_hub_model_rejects_mutating_completed_destination(tmp_path: Path) -> None:
    destination = tmp_path / "model"
    destination.mkdir()
    (destination / ".stage_complete").touch()

    with pytest.raises(ValueError, match="does not match"):
        stage_hub_model("org/model", "a" * 40, destination)


@pytest.mark.parametrize(
    "ref",
    [
        "local:../outside",
        "local:nested/../../outside",
        "local:../outside.tar",
        "local:.",
        "hub:org/model@../../outside",
        "hub:..@root",
    ],
)
def test_a_ref_that_leaves_the_staging_root_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    def fail_download(**_kwargs: object) -> None:
        raise AssertionError("a refused ref must not reach the hub")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fail_download)
    root = tmp_path / "store"
    root.mkdir()
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "weights.bin").write_bytes(b"weights")
    _write_tar(tmp_path / "outside.tar", {"weights.bin": b"weights"})
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))

    with pytest.raises(ValueError, match="staging root"):
        resolve_artifact(ref, root)
    with pytest.raises(ValueError, match="staging root"):
        staged_artifact(ref, root)

    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == before


def test_an_absolute_local_ref_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(ValueError, match="staging root"):
        resolve_artifact(f"local:{outside}", tmp_path / "store")

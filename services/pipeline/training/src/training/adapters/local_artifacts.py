from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path, PurePosixPath

from pipeline_artifacts.manifest import (
    MANIFEST_FILENAME,
    PUBLICATION_COMPLETE_MARKER,
    RUN_COMPLETE_MARKER,
    CheckpointManifest,
    ManifestFile,
    manifest_digest,
    serialize_manifest,
)

from training.adapters.atomic_file import replace_bytes
from training.adapters.checkpoint_inventory import local_checkpoint_files
from training.adapters.local_paths import parse_local_uri
from training.application.checkpoint_manifest import refuse_foreign_claim
from training.application.ports import PublicationProgress
from training.domain.models import (
    CHECKPOINT_COMPLETE,
    RUN_FAILURE_REASON,
    CheckpointRef,
    JobSpec,
    ProducedCheckpoint,
    PublishedCheckpointRef,
)

_CLAIM_SUFFIX = ".claim.json"
_PROGRESS = "progress.jsonl"


class LocalArtifactStore:
    def __init__(self, root: Path) -> None:
        self._root = root

    def committed_checkpoints(self, spec: JobSpec) -> list[ProducedCheckpoint]:
        checkpoints_root = self._run(spec) / "checkpoints"
        if not checkpoints_root.is_dir():
            return []
        checkpoints = [
            ProducedCheckpoint(step=int(path.name), path=str(path))
            for path in checkpoints_root.iterdir()
            if path.is_dir() and path.name.isdigit() and (path / CHECKPOINT_COMPLETE).is_file()
        ]
        return sorted(checkpoints, key=lambda checkpoint: checkpoint.step)

    def run_complete(self, spec: JobSpec) -> bool:
        return (self._run(spec) / RUN_COMPLETE_MARKER).is_file()

    def progress_lines(self, spec: JobSpec) -> list[str]:
        path = self._run(spec) / _PROGRESS
        return path.read_text().splitlines() if path.is_file() else []

    def failure_reason(self, spec: JobSpec) -> str | None:
        path = self._run(spec) / RUN_FAILURE_REASON
        return path.read_text() if path.is_file() else None

    def checkpoint_files(self, spec: JobSpec, produced: ProducedCheckpoint) -> tuple[ManifestFile, ...]:
        return local_checkpoint_files(Path(produced.path))

    def output_taken(self, spec: JobSpec) -> bool:
        destination = self._destination(spec)
        return destination.exists() or _claim_of(destination).exists()

    def publish_checkpoint(
        self,
        spec: JobSpec,
        produced: ProducedCheckpoint,
        manifest: CheckpointManifest,
        progress: PublicationProgress,
    ) -> PublishedCheckpointRef:
        destination = self._destination(spec)
        claim = _claim_of(destination)
        # The root is shared with inference staging and stock models, so an unclaimed directory is someone else's
        if not claim.exists() and destination.exists():
            raise FileExistsError(f"{destination} exists and was not published by training; choose another output")
        _claim(claim, destination, manifest)
        published = PublishedCheckpointRef(uri=spec.output.uri, manifest_digest=manifest_digest(manifest))
        marker = destination / PUBLICATION_COMPLETE_MARKER
        if marker.is_file():
            return published

        temporary = destination.with_name(f".{destination.name}.{spec.job_id}.tmp")
        if temporary.exists():
            shutil.rmtree(temporary)
        source = Path(produced.path)
        progress.started(sum(file.size for file in manifest.files))
        try:
            for file in manifest.files:
                target = temporary / file.path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / file.path, target)
                progress.transferred(file.size)
                progress.object_copied()
            replace_bytes(temporary / MANIFEST_FILENAME, serialize_manifest(manifest))
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        if destination.exists():
            _remove(destination)
        os.replace(temporary, destination)
        replace_bytes(marker, b"")
        return published

    def _destination(self, spec: JobSpec) -> Path:
        return self._root / spec.recipe_id / self._local_output_path(spec.output)

    def _run(self, spec: JobSpec) -> Path:
        return self._root / ".training" / "runs" / spec.job_id

    @staticmethod
    def _local_output_path(output: CheckpointRef) -> PurePosixPath:
        try:
            return parse_local_uri(output.uri)
        except ValueError as error:
            raise ValueError(f"local artifact store cannot publish {output.uri!r}") from error


def _claim_of(destination: Path) -> Path:
    # a sibling claim rather than mkdir of the destination, so the destination still appears atomically
    return destination.with_name(f".{destination.name}{_CLAIM_SUFFIX}")


def _claim(claim: Path, destination: Path, manifest: CheckpointManifest) -> None:
    """Atomically creates `claim` holding the manifest; a claim under another manifest names its owner"""
    claim.parent.mkdir(parents=True, exist_ok=True)
    staged = claim.with_name(f"{claim.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    staged.write_bytes(serialize_manifest(manifest))
    try:
        # link fails if the claim exists, and never exposes a half-written one
        os.link(staged, claim)
    except FileExistsError:
        refuse_foreign_claim(str(destination), claim.read_bytes(), manifest)
    finally:
        staged.unlink()


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()

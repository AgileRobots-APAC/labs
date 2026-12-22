"""Checkpoint-ref resolution (engine-side staging).

Checkpoint management lives in the engine. A checkpoint ref is staged — resolved and, if remote,
downloaded — into the shared checkpoints store before load. The sidecar then receives only
a ref relative to that store, which it joins onto its own read-only mount of the same volume.

Two explicit schemes:

- ``local:<rel>`` — assert ``<rel>`` already exists under the shared
  ``checkpoints_dir``; return it unchanged.
- ``hub:<repo>@checkpoints/<step>`` / ``hub:<repo>@root`` — download-if-missing
  into ``checkpoints_dir`` under a deterministic layout; return the ref relative to it.

A bare ref with no ``scheme:`` prefix is treated as ``local`` for convenience.

Every scheme returns a path relative to ``checkpoints_dir`` because the sidecar resolves it against
its own mount namespace, which differs from the engine's.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from loguru import logger
from pipeline_artifacts import extracted_ref, resolve_artifact, staged_artifact

from policies.checkpoint_manifests import (
    CheckpointManifestError,
    CheckpointProvenance,
    CheckpointRefError,
    checkpoint_path,
    has_manifest,
    is_published,
    read_checkpoint_manifest,
)


def _is_staged(target: str) -> bool:
    return is_published(Path(target))


def resolve_checkpoint(ref: str, checkpoints_dir: str) -> str:
    """Stage a ``scheme:value`` checkpoint ref and return a ref relative to ``checkpoints_dir``."""
    return resolve_artifact(ref, checkpoints_dir)


def staged_relative_ref(ref: str, checkpoints_dir: str) -> str | None:
    """Relative ref for a durably-completed stage, else None — filesystem only."""
    return staged_artifact(ref, checkpoints_dir)


@dataclass(frozen=True)
class LocalCheckpoint:
    """A loadable checkpoint already present under a policy's staging root.

    ``provenance`` is None for a legacy or Hub checkpoint, and for a published one whose manifest is unreadable.
    """

    relative_ref: str
    staged: bool
    provenance: CheckpointProvenance | None = None


def list_local_checkpoints(checkpoints_dir: str) -> list[LocalCheckpoint]:
    """List loadable checkpoints under ``checkpoints_dir``, newest-looking last.

    A run directory is expanded into its ``checkpoints/<step>`` entries because that step dir — not its parent — is
    what the sidecars load. A directory with no marker of its own lists the published or staged outputs it holds.
    """
    if not os.path.isdir(checkpoints_dir):
        return []

    found: list[LocalCheckpoint] = []
    for name in sorted(os.listdir(checkpoints_dir)):
        if name.startswith("."):
            continue
        path = os.path.join(checkpoints_dir, name)
        if os.path.isfile(path):
            # an archive loads only as the sibling dir staging extracts it into, which lists on its own
            extracted = extracted_ref(name)
            if extracted is not None and not _is_staged(os.path.join(checkpoints_dir, extracted)):
                found.append(LocalCheckpoint(relative_ref=name, staged=False))
            continue
        if has_manifest(Path(path)):
            found.append(_published_output(Path(path), name))
            continue
        steps = _step_dirs(path)
        if steps:
            found.extend(
                LocalCheckpoint(
                    relative_ref=f"{name}/checkpoints/{step}",
                    staged=_is_staged(path) or _is_staged(os.path.join(path, "checkpoints", step)),
                )
                for step in steps
            )
            continue
        if _is_staged(path):
            found.append(LocalCheckpoint(relative_ref=name, staged=True))
            continue
        found.extend(
            _held_outputs(Path(checkpoints_dir), Path(path)) or [LocalCheckpoint(relative_ref=name, staged=False)]
        )
    return [checkpoint for checkpoint in found if _loadable(checkpoints_dir, checkpoint.relative_ref)]


def _held_outputs(checkpoints_dir: Path, container: Path) -> list[LocalCheckpoint]:
    found: list[LocalCheckpoint] = []
    for directory, subdirectories, _ in os.walk(container):
        current = Path(directory)
        relative_ref = current.relative_to(checkpoints_dir).as_posix()
        if has_manifest(current):
            subdirectories.clear()  # an output's own files are not further checkpoints
            found.append(_published_output(current, relative_ref))
        elif current != container and is_published(current):
            subdirectories.clear()
            found.append(LocalCheckpoint(relative_ref=relative_ref, staged=True))
        else:
            subdirectories[:] = sorted(name for name in subdirectories if not name.startswith("."))
    return found


def _loadable(checkpoints_dir: str, relative_ref: str) -> bool:
    try:
        checkpoint_path(Path(checkpoints_dir), relative_ref)
    except CheckpointRefError:
        return False
    return True


def _published_output(directory: Path, relative_ref: str) -> LocalCheckpoint:
    try:
        manifest = read_checkpoint_manifest(directory)
    except CheckpointManifestError as error:
        logger.warning(f"Listing {relative_ref!r} as not loadable: {error}")
        return LocalCheckpoint(relative_ref=relative_ref, staged=False)
    return LocalCheckpoint(
        relative_ref=relative_ref,
        staged=is_published(directory),
        provenance=CheckpointProvenance.of(manifest),
    )


def _step_dirs(run_dir: str) -> list[str]:
    steps_root = os.path.join(run_dir, "checkpoints")
    if not os.path.isdir(steps_root):
        return []
    return sorted(
        name
        for name in os.listdir(steps_root)
        if not name.startswith(".") and os.path.isdir(os.path.join(steps_root, name))
    )

"""Checks an artifact's files against its manifest: sizes from a listing, or content by re-hashing"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path

from pipeline_artifacts.manifest import (
    COMPLETION_MARKERS,
    MANIFEST_FILENAME,
    CheckpointManifest,
    DatasetManifest,
    ManifestFile,
)

_HASH_CHUNK_SIZE = 1 << 20


def dataset_inventory_violations(manifest: DatasetManifest, sizes: Mapping[str, int]) -> list[str]:
    return manifest_file_violations(manifest.files, sizes) + unlisted_dataset_violations(manifest, sizes)


def manifest_file_violations(files: Iterable[ManifestFile], sizes: Mapping[str, int]) -> list[str]:
    violations = []
    for file in files:
        if file.path not in sizes:
            violations.append(f"{file.path}: missing")
        elif sizes[file.path] != file.size:
            violations.append(f"{file.path}: manifest size {file.size}, found {sizes[file.path]}")
    return violations


def unlisted_dataset_paths(manifest: DatasetManifest, paths: Iterable[str]) -> list[str]:
    """Paths the manifest does not list, except itself and the completion markers; lerobot may read any file."""
    allowed = {MANIFEST_FILENAME} | COMPLETION_MARKERS | {file.path for file in manifest.files}
    return [path for path in sorted(paths) if path not in allowed]


def unlisted_dataset_violations(manifest: DatasetManifest, paths: Iterable[str]) -> list[str]:
    return [f"{path}: not in the manifest" for path in unlisted_dataset_paths(manifest, paths)]


def first_content_mismatch(root: Path, manifest: DatasetManifest | CheckpointManifest) -> str | None:
    """The first manifest path under `root` that is missing or whose sha256 differs, or None"""
    for file in manifest.files:
        path = root / file.path
        if not path.is_file() or path.stat().st_size != file.size or file_sha256(path) != file.sha256:
            return file.path
    return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()

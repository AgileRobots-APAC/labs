"""Launch-time dataset check: the bytes lerobot is about to read must be the ones the job was submitted with"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Protocol

from pipeline_artifacts.manifest import MANIFEST_FILENAME, DatasetManifest, manifest_digest, parse_manifest
from pipeline_artifacts.manifest_verification import first_content_mismatch, unlisted_dataset_paths
from pydantic import ValidationError

from training.domain.models import RUN_FAILURE_REASON

_LOGGER = logging.getLogger(__name__)
_LAUNCH_FAILURE_EXIT_CODE = 3


class FailureSync(Protocol):
    def upload(self, run: Path, *, complete: bool) -> None: ...


def dataset_integrity_failure(dataset: Path, pinned_manifest_digest: str) -> str | None:
    """`dataset_integrity: <path>` for the first file that differs from the pinned manifest, else None"""
    started = time.monotonic()
    manifest = _pinned_manifest(dataset, pinned_manifest_digest)
    if manifest is None:
        return f"dataset_integrity: {MANIFEST_FILENAME}"
    paths = (path.relative_to(dataset).as_posix() for path in dataset.rglob("*") if path.is_file())
    unlisted = unlisted_dataset_paths(manifest, paths)
    if unlisted:
        return f"dataset_integrity: {unlisted[0]}"
    mismatch = first_content_mismatch(dataset, manifest)
    if mismatch is not None:
        return f"dataset_integrity: {mismatch}"
    total_bytes = sum(file.size for file in manifest.files)
    _LOGGER.info(
        "Verified %d dataset files (%.1f GB) against %s in %.1fs",
        len(manifest.files),
        total_bytes / 1e9,
        pinned_manifest_digest,
        time.monotonic() - started,
    )
    return None


def record_launch_failure(run: Path, reason: str, run_sync: FailureSync | None) -> int:
    run.mkdir(parents=True, exist_ok=True)
    (run / RUN_FAILURE_REASON).write_text(reason)
    if run_sync is not None:
        run_sync.upload(run, complete=False)
    _LOGGER.error("Refusing to start training: %s", reason)
    return _LAUNCH_FAILURE_EXIT_CODE


def _pinned_manifest(dataset: Path, pinned_manifest_digest: str) -> DatasetManifest | None:
    try:
        manifest = parse_manifest((dataset / MANIFEST_FILENAME).read_bytes())
    except (OSError, ValidationError):
        return None
    if not isinstance(manifest, DatasetManifest) or manifest_digest(manifest) != pinned_manifest_digest:
        return None
    return manifest

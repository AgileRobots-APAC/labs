from __future__ import annotations

from pathlib import Path

from pipeline_artifacts.manifest import ManifestFile

from training.application.checkpoint_manifest import verified_checkpoint_files
from training.domain.models import CHECKPOINT_FILES


def local_checkpoint_files(checkpoint: Path) -> tuple[ManifestFile, ...]:
    inventory = checkpoint / CHECKPOINT_FILES
    sizes = {
        path.relative_to(checkpoint).as_posix(): path.stat().st_size
        for path in checkpoint.rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    return verified_checkpoint_files(inventory.read_bytes() if inventory.is_file() else None, sizes, str(checkpoint))

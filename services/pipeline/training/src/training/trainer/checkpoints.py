from __future__ import annotations

import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from pipeline_artifacts.manifest import RUN_COMPLETE_MARKER, ManifestFile, serialize_files
from pipeline_artifacts.manifest_verification import file_sha256
from pipeline_configs.base_config import BUNDLED_BASE_CONFIG_DIR, missing_base_config_files

from training.domain.models import CHECKPOINT_COMPLETE, CHECKPOINT_FILES

_TRAIN_CONFIG = Path("pretrained_model/train_config.json")
_BUNDLED_BASE_CONFIG = Path("pretrained_model") / BUNDLED_BASE_CONFIG_DIR
_TRAINING_STATE_FILES = (
    Path("training_state/optimizer_param_groups.json"),
    Path("training_state/optimizer_state.safetensors"),
    Path("training_state/rng_state.safetensors"),
    Path("training_state/scheduler_state.json"),
    Path("training_state/training_step.json"),
)


def _is_resumable(checkpoint: Path) -> bool:
    return (checkpoint / _TRAIN_CONFIG).is_file() and all(
        (checkpoint / relative).is_file() for relative in _TRAINING_STATE_FILES
    )


@dataclass(frozen=True)
class BaseConfigSource:
    """A base model dir and the config files of it that each checkpoint bundles."""

    base_model: Path
    files: tuple[str, ...]


def base_config_failure(source: BaseConfigSource) -> str | None:
    """`base_model: lacks <files>` for the config files its checkpoints must bundle but it misses, else None."""
    missing = missing_base_config_files(source.base_model, source.files)
    return f"base_model: lacks {', '.join(missing)}" if missing else None


class CheckpointStager:
    def __init__(self, trainer_output: Path, run: Path, base_config_source: BaseConfigSource | None = None) -> None:
        if base_config_source is not None and (failure := base_config_failure(base_config_source)):
            raise ValueError(failure)
        self._base_config_source = base_config_source
        self._source_root = trainer_output / "checkpoints"
        self._destination_root = run / "checkpoints"
        self._observed: dict[int, tuple[tuple[str, int, int, str | None], ...]] = {}

    def stage_available(self) -> list[int]:
        staged: list[int] = []
        if not self._source_root.is_dir():
            return staged
        for source in sorted(self._source_root.iterdir(), key=lambda path: path.name):
            if not source.is_dir() or not source.name.isdigit() or not _is_resumable(source):
                continue
            step = int(source.name)
            destination = self._destination_root / source.name
            if (destination / CHECKPOINT_COMPLETE).is_file():
                continue
            signature = self._signature(source)
            if self._observed.get(step) != signature:
                self._observed[step] = signature
                continue
            if self._stage(source, destination, signature):
                staged.append(step)
        return staged

    def stage_final(self) -> list[int]:
        # A checkpoint first seen at process exit needs a second unchanged observation before commit
        staged = self.stage_available()
        staged.extend(self.stage_available())
        return staged

    def _stage(
        self,
        source: Path,
        destination: Path,
        signature: tuple[tuple[str, int, int, str | None], ...],
    ) -> bool:
        self._destination_root.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        try:
            shutil.copytree(source, temporary, symlinks=True)
            if self._signature(source) != signature:
                return False
            if self._base_config_source is not None:
                _bundle_base_config(self._base_config_source, temporary / _BUNDLED_BASE_CONFIG)
            # hashed here while the bytes are local and hot; on AWS Batch the service only ever sees S3 copies
            _replace_bytes(temporary / CHECKPOINT_FILES, serialize_files(_payload_files(temporary)))
            _replace_bytes(temporary / CHECKPOINT_COMPLETE, b"")
            os.replace(temporary, destination)
            return True
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    @staticmethod
    def _signature(root: Path) -> tuple[tuple[str, int, int, str | None], ...]:
        entries: list[tuple[str, int, int, str | None]] = []
        for path in sorted(root.rglob("*")):
            stat = path.lstat()
            link_target = os.readlink(path) if path.is_symlink() else None
            entries.append((str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns, link_target))
        return tuple(entries)


def _bundle_base_config(source: BaseConfigSource, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in source.files:
        shutil.copyfile(source.base_model / name, destination / name)


def _payload_files(checkpoint: Path) -> list[ManifestFile]:
    return [
        ManifestFile(path=path.relative_to(checkpoint).as_posix(), size=path.stat().st_size, sha256=file_sha256(path))
        for path in sorted(checkpoint.rglob("*"))
        if path.is_file() and not path.is_symlink()
    ]


def resume_arguments(run: Path) -> list[str]:
    checkpoint = resumable_checkpoint(run)
    if checkpoint is None:
        return []
    return ["--resume=true", f"--config_path={checkpoint / _TRAIN_CONFIG}"]


def resumable_checkpoint(run: Path) -> Path | None:
    checkpoints_root = run / "checkpoints"
    if not checkpoints_root.is_dir():
        return None
    checkpoint_directories = [path for path in checkpoints_root.iterdir() if path.is_dir()]
    candidates = [
        path
        for path in checkpoint_directories
        if path.name.isdigit() and (path / CHECKPOINT_COMPLETE).is_file() and _is_resumable(path)
    ]
    if not candidates:
        if checkpoint_directories:
            raise RuntimeError(f"checkpoint tree {checkpoints_root} has no valid committed checkpoint")
        return None
    return max(candidates, key=lambda path: int(path.name))


def mark_run_complete(run: Path, trainer_exit_code: int) -> None:
    if trainer_exit_code == 0:
        _replace_bytes(run / RUN_COMPLETE_MARKER, b"")


def _replace_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)

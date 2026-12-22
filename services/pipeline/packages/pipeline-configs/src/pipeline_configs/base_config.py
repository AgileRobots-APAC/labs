"""The base-model config files a checkpoint bundles beside its weights, shared by every recipe that bundles them."""

from __future__ import annotations

from pathlib import Path

# Under the checkpoint's LeRobot model dir (``pretrained_model/``), so the model dir alone stays loadable
BUNDLED_BASE_CONFIG_DIR = "base_model_config"


def missing_base_config_files(directory: Path, files: tuple[str, ...]) -> list[str]:
    """The ``files`` absent from ``directory``, in bundle order."""
    return [name for name in files if not (directory / name).is_file()]

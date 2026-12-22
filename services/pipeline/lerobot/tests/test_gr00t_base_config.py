"""Which base-model config dir a GR00T checkpoint is rebuilt from; no torch or LeRobot involved."""

from __future__ import annotations

from pathlib import Path

import pytest
from pipeline_configs.gr00t_base_config import BASE_CONFIG_FILES

from gr00t_base_config import resolve_base_config_dir


def _base_config(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name in BASE_CONFIG_FILES:
        (directory / name).write_text("{}")
    return directory


def test_the_bundled_base_config_is_used(tmp_path: Path) -> None:
    bundled = _base_config(tmp_path / "base_model_config")

    assert resolve_base_config_dir(tmp_path) == bundled


def test_an_incomplete_bundle_is_refused(tmp_path: Path) -> None:
    (_base_config(tmp_path / "base_model_config") / "statistics.json").unlink()

    with pytest.raises(FileNotFoundError, match=r"lacks statistics\.json"):
        resolve_base_config_dir(tmp_path)


def test_a_checkpoint_without_a_bundle_is_refused_naming_the_files_to_copy_in(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as refused:
        resolve_base_config_dir(tmp_path)

    message = str(refused.value)
    assert str(tmp_path / "base_model_config") in message
    assert all(name in message for name in BASE_CONFIG_FILES)

"""Whether a MolmoAct2 fine-tune may be served on a given base; no torch or LeRobot involved."""

from __future__ import annotations

from pathlib import Path

import pytest
from molmoact2_fixture import base_dir, bundled_checkpoint

from molmoact2_base_config import require_trained_base


def test_a_base_matching_the_bundle_is_accepted(tmp_path: Path) -> None:
    require_trained_base(bundled_checkpoint(tmp_path), base_dir(tmp_path / "serving"))


def test_a_base_with_a_differing_file_is_refused_naming_it(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"another base.*: chat_template\.jinja differ"):
        require_trained_base(bundled_checkpoint(tmp_path, "custom template"), base_dir(tmp_path / "serving"))


def test_a_base_lacking_a_bundled_file_is_refused_naming_it(tmp_path: Path) -> None:
    serving = base_dir(tmp_path / "serving")
    (serving / "tokenizer.json").unlink()

    with pytest.raises(ValueError, match=r": tokenizer\.json differ"):
        require_trained_base(bundled_checkpoint(tmp_path), serving)


def test_a_checkpoint_without_a_bundle_is_refused(tmp_path: Path) -> None:
    model_dir = tmp_path / "checkpoint"
    model_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="base_model_config"):
        require_trained_base(model_dir, base_dir(tmp_path / "serving"))

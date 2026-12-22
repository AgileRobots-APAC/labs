"""_resolve_model_dir: pick the dir that actually holds config.json (flat vs nested layouts)."""

from __future__ import annotations

from pathlib import Path

from policy_wrapper import _resolve_model_dir


def _write_config(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text('{"type": "pi05"}')


def test_flat_layout_returned_unchanged(tmp_path: Path) -> None:
    """A dir with config.json at its root (e.g. a Hub repo) is used as-is."""
    _write_config(tmp_path)
    assert _resolve_model_dir(str(tmp_path)) == str(tmp_path)


def test_nested_pretrained_model_is_descended(tmp_path: Path) -> None:
    """A LeRobot training output nesting config under pretrained_model/ is descended into."""
    nested = tmp_path / "pretrained_model"
    _write_config(nested)
    assert _resolve_model_dir(str(tmp_path)) == str(nested)


def test_missing_config_returned_unchanged(tmp_path: Path) -> None:
    """No config anywhere: return the input so from_pretrained raises its own clear error."""
    assert _resolve_model_dir(str(tmp_path)) == str(tmp_path)


def test_root_config_preferred_over_nested(tmp_path: Path) -> None:
    """A root config short-circuits before probing the nested subdir."""
    _write_config(tmp_path)
    _write_config(tmp_path / "pretrained_model")
    assert _resolve_model_dir(str(tmp_path)) == str(tmp_path)

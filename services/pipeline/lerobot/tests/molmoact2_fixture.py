"""MolmoAct2 base and checkpoint dirs on disk, for the sidecar's MolmoAct2 tests."""

from __future__ import annotations

from pathlib import Path

from pipeline_configs.molmoact2_base_config import BASE_CONFIG_FILES

STOCK_CHAT_TEMPLATE = "stock template"


def base_dir(root: Path, chat_template: str = STOCK_CHAT_TEMPLATE) -> Path:
    root.mkdir(parents=True)
    for name in BASE_CONFIG_FILES:
        (root / name).write_text(chat_template if name == "chat_template.jinja" else "{}")
    return root


def bundled_checkpoint(tmp_path: Path, chat_template: str = STOCK_CHAT_TEMPLATE) -> Path:
    """A checkpoint dir bundling the config of a base with ``chat_template``."""
    model_dir = tmp_path / "checkpoint"
    base_dir(model_dir / "base_model_config", chat_template)
    return model_dir

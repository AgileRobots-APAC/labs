"""Whether a MolmoAct2 fine-tune may be served on a base other than the one its trainer recorded."""

from __future__ import annotations

import filecmp
from pathlib import Path

from pipeline_configs.base_config import BUNDLED_BASE_CONFIG_DIR
from pipeline_configs.molmoact2_base_config import BASE_CONFIG_FILES


def require_trained_base(model_dir: Path, serving_base: Path) -> None:
    """Refuse ``serving_base`` when its config files differ from the ones ``model_dir`` bundled at training."""
    bundled = model_dir / BUNDLED_BASE_CONFIG_DIR
    if not bundled.is_dir():
        raise FileNotFoundError(
            f"MolmoAct2 checkpoint has no {bundled}; checkpoints trained before it was bundled need it added by hand: "
            f"copy {', '.join(BASE_CONFIG_FILES)} from the base model it was fine-tuned from into it"
        )
    differing = [name for name in BASE_CONFIG_FILES if not _same_file(bundled / name, serving_base / name)]
    if differing:
        raise ValueError(
            f"MolmoAct2 checkpoint {model_dir} was fine-tuned from another base than {serving_base}:"
            f" {', '.join(differing)} differ from its {bundled}"
        )


def _same_file(bundled: Path, serving: Path) -> bool:
    return bundled.is_file() and serving.is_file() and filecmp.cmp(bundled, serving, shallow=False)

"""Find the base-model config files a GR00T checkpoint is rebuilt from, without its base weights."""

from __future__ import annotations

from pathlib import Path

from pipeline_configs.base_config import BUNDLED_BASE_CONFIG_DIR, missing_base_config_files
from pipeline_configs.gr00t_base_config import BASE_CONFIG_FILES


def resolve_base_config_dir(model_dir: Path) -> Path:
    """The base config dir bundled in ``model_dir``; a checkpoint without a complete one is refused."""
    bundled = model_dir / BUNDLED_BASE_CONFIG_DIR
    if not bundled.is_dir():
        raise FileNotFoundError(
            f"GR00T checkpoint has no {bundled}; checkpoints trained before it was bundled need it added by hand: "
            f"copy {', '.join(BASE_CONFIG_FILES)} from the N1.7 base model it was fine-tuned from into it"
        )
    missing = missing_base_config_files(bundled, BASE_CONFIG_FILES)
    if missing:
        raise FileNotFoundError(f"GR00T base config {bundled} lacks {', '.join(missing)}")
    return bundled

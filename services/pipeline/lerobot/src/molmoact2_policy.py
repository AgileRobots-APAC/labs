"""Load a MolmoAct2 checkpoint for serving, whatever base path its trainer recorded."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from loguru import logger

from loaded_policy import LoadedPolicy
from molmoact2_base_config import require_trained_base

# Where the training service stages the stock base under the checkpoints root
_STAGED_BASE = os.path.join("molmoact2", "base-models", "molmoact2-base")
_PINNED_HUB_BASE = ("allenai/MolmoAct2", "e432d85f6e039edca44afb93c262f3084ab72a9c")


def load_molmoact2_policy(model_dir: str, checkpoints_mount_dir: str) -> LoadedPolicy:
    """Build the policy from a serving config, and point its input packer at the same base."""
    # Imported here so the slow torch + lerobot import is paid only when a MolmoAct2 policy loads
    from lerobot.policies.factory import get_policy_class  # type: ignore  # noqa: PLC0415

    config = _serving_config(model_dir, checkpoints_mount_dir)
    policy = get_policy_class("molmoact2").from_pretrained(model_dir, config=config)
    return LoadedPolicy(
        policy,
        {
            "molmoact2_pack_inputs": {
                "checkpoint_path": config.checkpoint_path,
                "checkpoint_revision": config.checkpoint_revision,
            }
        },
    )


def _serving_config(model_dir: str, checkpoints_mount_dir: str) -> Any:  # noqa: ANN401
    from lerobot.configs.policies import PreTrainedConfig  # type: ignore  # noqa: PLC0415
    from lerobot.policies.molmoact2.utils_molmoact2 import resolve_checkpoint_location  # type: ignore  # noqa: PLC0415

    config = PreTrainedConfig.from_pretrained(model_dir)
    # Only a missing absolute path is the trainer container's base mount; a Hub id keeps its recorded revision
    recorded_base = config.checkpoint_path or ""
    if os.path.isabs(recorded_base) and not os.path.exists(recorded_base):
        config.checkpoint_path, config.checkpoint_revision = _serving_base(checkpoints_mount_dir)
        serving = resolve_checkpoint_location(config.checkpoint_path, revision=config.checkpoint_revision)
        require_trained_base(Path(model_dir), Path(serving))
        logger.info(
            f"molmoact2 base {recorded_base!r} is absent here; building from {config.checkpoint_path!r}"
            f" (revision {config.checkpoint_revision})"
        )
    return config


def _serving_base(checkpoints_mount_dir: str) -> tuple[str, str | None]:
    """The staged base when present, else the pinned Hub revision (from the HF cache when offline)."""
    staged = os.path.join(checkpoints_mount_dir, _STAGED_BASE)
    if os.path.isfile(os.path.join(staged, "config.json")):
        return staged, None
    return _PINNED_HUB_BASE

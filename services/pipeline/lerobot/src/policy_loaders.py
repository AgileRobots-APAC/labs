"""Per-family policy loaders: each builds its policy and the preprocessor overrides serving it needs."""

from __future__ import annotations

from collections.abc import Callable

from configs.lerobot import load_lerobot_config
from loaded_policy import LoadedPolicy


def _load_gr00t(model_dir: str) -> LoadedPolicy:
    """Build GR00T from its base config alone; LeRobot's own load would first read 6.5 GB of base weights."""
    # Imported here so the slow torch + GR00T model import is paid only when a GR00T policy loads
    from gr00t_policy import load_gr00t_policy  # noqa: PLC0415

    return LoadedPolicy(load_gr00t_policy(model_dir))


def _load_molmoact2(model_dir: str) -> LoadedPolicy:
    """Load against the sidecar's checkpoints root, where a fine-tune's base may be staged."""
    from molmoact2_policy import load_molmoact2_policy  # noqa: PLC0415

    return load_molmoact2_policy(model_dir, load_lerobot_config().checkpoints_mount_dir)


_FAMILY_LOADERS: dict[str, Callable[[str], LoadedPolicy]] = {"gr00t": _load_gr00t, "molmoact2": _load_molmoact2}


def load_policy(policy_type: str, model_dir: str) -> LoadedPolicy:
    """Load with the family's registered loader, else as LeRobot saved the checkpoint."""
    loader = _FAMILY_LOADERS.get(policy_type)
    if loader is not None:
        return loader(model_dir)
    from lerobot.policies.factory import get_policy_class  # type: ignore  # noqa: PLC0415

    return LoadedPolicy(get_policy_class(policy_type).from_pretrained(model_dir))

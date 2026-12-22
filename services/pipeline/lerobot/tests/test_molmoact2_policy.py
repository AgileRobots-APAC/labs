"""load_molmoact2_policy: serve a MolmoAct2 checkpoint whatever base path its trainer recorded."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from molmoact2_fixture import base_dir, bundled_checkpoint

from molmoact2_policy import load_molmoact2_policy

TRAINER_BASE = "/workspace/base_model"
PINNED_HUB_BASE = ("allenai/MolmoAct2", "e432d85f6e039edca44afb93c262f3084ab72a9c")


def _fake_lerobot(
    monkeypatch: pytest.MonkeyPatch, config: SimpleNamespace, hub_snapshot: Path | None = None
) -> SimpleNamespace:
    policy_cls = SimpleNamespace(from_pretrained=MagicMock(return_value=SimpleNamespace(config=config)))
    factory = ModuleType("lerobot.policies.factory")
    factory.get_policy_class = MagicMock(return_value=policy_cls)  # type: ignore[attr-defined]
    policies = ModuleType("lerobot.configs.policies")
    policies.PreTrainedConfig = SimpleNamespace(from_pretrained=MagicMock(return_value=config))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lerobot.policies.factory", factory)
    monkeypatch.setitem(sys.modules, "lerobot.configs.policies", policies)
    utils = ModuleType("lerobot.policies.molmoact2.utils_molmoact2")
    # a local base resolves to itself, a Hub id to its downloaded snapshot
    utils.resolve_checkpoint_location = lambda base, revision=None: (  # type: ignore[attr-defined]
        base if Path(base).exists() else str(hub_snapshot)
    )
    monkeypatch.setitem(sys.modules, "lerobot.policies.molmoact2.utils_molmoact2", utils)
    return policy_cls


def _trained_config(base: str = TRAINER_BASE, revision: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(checkpoint_path=base, checkpoint_revision=revision)


def test_fine_tune_builds_on_the_base_staged_under_the_checkpoints_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    staged = base_dir(tmp_path / "mount" / "molmoact2" / "base-models" / "molmoact2-base")
    config = _trained_config()
    _fake_lerobot(monkeypatch, config)

    load_molmoact2_policy(str(bundled_checkpoint(tmp_path)), str(tmp_path / "mount"))

    assert (config.checkpoint_path, config.checkpoint_revision) == (str(staged), None)


def test_fine_tune_without_a_staged_base_builds_on_the_pinned_hub_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = _trained_config()
    _fake_lerobot(monkeypatch, config, hub_snapshot=base_dir(tmp_path / "snapshot"))

    load_molmoact2_policy(str(bundled_checkpoint(tmp_path)), str(tmp_path / "mount"))

    assert (config.checkpoint_path, config.checkpoint_revision) == PINNED_HUB_BASE


def test_a_fine_tune_of_another_base_is_refused_instead_of_served_on_the_stock_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base_dir(tmp_path / "mount" / "molmoact2" / "base-models" / "molmoact2-base")
    _fake_lerobot(monkeypatch, _trained_config())

    with pytest.raises(ValueError, match=r"another base.*: chat_template\.jinja differ"):
        load_molmoact2_policy(str(bundled_checkpoint(tmp_path, "custom template")), str(tmp_path / "mount"))


@pytest.mark.parametrize(
    ("base", "revision"),
    [("someone/MolmoAct2-variant", "abc123"), ("relative/base", None)],
    ids=["hub-id", "relative-path"],
)
def test_a_base_that_is_not_a_missing_absolute_path_is_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base: str, revision: str | None
) -> None:
    config = _trained_config(base, revision)
    _fake_lerobot(monkeypatch, config)

    load_molmoact2_policy(str(bundled_checkpoint(tmp_path)), str(tmp_path / "mount"))

    assert (config.checkpoint_path, config.checkpoint_revision) == (base, revision)


def test_an_existing_absolute_base_is_kept(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = _trained_config(str(tmp_path))
    _fake_lerobot(monkeypatch, config)

    load_molmoact2_policy(str(bundled_checkpoint(tmp_path)), str(tmp_path / "mount"))

    assert config.checkpoint_path == str(tmp_path)


def test_policy_and_input_packer_are_built_on_the_same_base(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # the saved packer records the same trainer-only base path as the policy config
    config = _trained_config()
    policy_cls = _fake_lerobot(monkeypatch, config, hub_snapshot=base_dir(tmp_path / "snapshot"))
    model_dir = str(bundled_checkpoint(tmp_path))

    loaded = load_molmoact2_policy(model_dir, str(tmp_path / "mount"))

    policy_cls.from_pretrained.assert_called_once_with(model_dir, config=config)
    assert loaded.preprocessor_overrides == {
        "molmoact2_pack_inputs": {"checkpoint_path": PINNED_HUB_BASE[0], "checkpoint_revision": PINNED_HUB_BASE[1]}
    }

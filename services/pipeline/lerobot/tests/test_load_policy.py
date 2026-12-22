"""load_policy: a registered family loader builds the policy and its overrides; others load as LeRobot saved them."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

import policy_loaders
from loaded_policy import LoadedPolicy
from policy_loaders import load_policy


def test_gr00t_is_loaded_over_its_base_config_without_processor_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    gr00t = ModuleType("gr00t_policy")
    gr00t.load_gr00t_policy = MagicMock(return_value="gr00t policy")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gr00t_policy", gr00t)

    assert load_policy("gr00t", "/ckpt/pretrained_model") == LoadedPolicy("gr00t policy")
    gr00t.load_gr00t_policy.assert_called_once_with("/ckpt/pretrained_model")


def test_molmoact2_is_loaded_against_the_sidecar_checkpoints_root(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded = LoadedPolicy("molmoact2 policy", {"molmoact2_pack_inputs": {"checkpoint_path": "/base"}})
    molmoact2 = ModuleType("molmoact2_policy")
    molmoact2.load_molmoact2_policy = MagicMock(return_value=loaded)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "molmoact2_policy", molmoact2)
    monkeypatch.setattr(
        policy_loaders, "load_lerobot_config", lambda: SimpleNamespace(checkpoints_mount_dir="/data/checkpoints")
    )

    assert load_policy("molmoact2", "/ckpt") is loaded
    molmoact2.load_molmoact2_policy.assert_called_once_with("/ckpt", "/data/checkpoints")


def test_unregistered_families_load_through_the_lerobot_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    policy_cls = SimpleNamespace(from_pretrained=MagicMock(return_value="pi05 policy"))
    factory = ModuleType("lerobot.policies.factory")
    factory.get_policy_class = MagicMock(return_value=policy_cls)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lerobot.policies.factory", factory)

    assert load_policy("pi05", "/ckpt") == LoadedPolicy("pi05 policy")
    factory.get_policy_class.assert_called_once_with("pi05")
    policy_cls.from_pretrained.assert_called_once_with("/ckpt")


def test_a_registered_family_supplies_its_own_processor_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded = LoadedPolicy("custom policy", {"custom_step": {"path": "/base"}})
    loader = MagicMock(return_value=loaded)
    monkeypatch.setitem(policy_loaders._FAMILY_LOADERS, "custom", loader)

    assert load_policy("custom", "/ckpt") is loaded
    loader.assert_called_once_with("/ckpt")


def test_processor_overrides_add_the_sidecar_device_to_the_family_overrides() -> None:
    loaded = LoadedPolicy("policy", {"custom_step": {"path": "/base"}})

    assert loaded.processor_overrides("cuda:1") == {
        "custom_step": {"path": "/base"},
        "device_processor": {"device": "cuda:1"},
    }


def test_the_sidecar_device_wins_over_a_family_device_override() -> None:
    loaded = LoadedPolicy("policy", {"device_processor": {"device": "cpu"}})

    assert loaded.processor_overrides("cuda:0") == {"device_processor": {"device": "cuda:0"}}

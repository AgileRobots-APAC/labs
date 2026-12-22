"""GR00T built from its base config alone; pinned to the LeRobot code the override mirrors."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import lerobot  # type: ignore[import-untyped]
import pytest
import torch
from lerobot.configs.policies import PreTrainedConfig  # type: ignore[import-untyped]
from lerobot.policies.groot.groot_n1_7 import GR00TN17, GR00TN17Config  # type: ignore[import-untyped]
from lerobot.policies.groot.modeling_groot import GrootPolicy  # type: ignore[import-untyped]
from pipeline_configs.gr00t_base_config import BASE_CONFIG_FILES
from safetensors.torch import save_model
from transformers.modeling_utils import PreTrainedModel

import gr00t_policy
from gr00t_policy import GrootPolicyFromBaseConfig, load_gr00t_policy

# Upgrading LeRobot must fail here until GrootPolicyFromBaseConfig._create_groot_model is re-mirrored
_MIRRORED_SOURCES = {
    GrootPolicy._create_groot_model: "581a1f83644325235620d3371338d2ba77bde1147e8d37b457fe1e0a7dfc25bc",
    GR00TN17.from_pretrained: "9293c41c34ab48e85f47bf8785ed1ca42df4ca57b4e43c33cb4e786e335f32cc",
}


def test_the_mirrored_lerobot_code_is_unchanged() -> None:
    assert lerobot.__version__ == "0.7.0"
    for function, digest in _MIRRORED_SOURCES.items():
        assert hashlib.sha256(inspect.getsource(function).encode()).hexdigest() == digest, function.__qualname__


def _policy_config(**overrides: Any) -> SimpleNamespace:
    config = {
        "base_model_path": "/ckpt/pretrained_model/base_model_config",
        "tune_llm": False,
        "tune_visual": True,
        "tune_projector": True,
        "tune_diffusion_model": False,
        "tune_vlln": True,
        "tune_top_llm_layers": 4,
        "use_flash_attention": False,
        "num_inference_timesteps": None,
        "rtc_ramp_rate": None,
        "dtype": torch.bfloat16,
    }
    return SimpleNamespace(**{**config, **overrides})


class _Build:
    """Stands in for GR00TN17's config load and construction, recording how the model was built."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.config_overrides: dict[str, Any] = {}
        self.construction: dict[str, Any] = {}
        self.model = MagicMock()
        self.model.config.tune_top_llm_layers = 4
        self.cast_to_fp32 = MagicMock()
        monkeypatch.setattr(GR00TN17Config, "from_pretrained", self._load_config)
        monkeypatch.setattr(GR00TN17, "_from_config", self._from_config)
        monkeypatch.setattr(gr00t_policy, "_tie_unused_qwen_lm_head", MagicMock())
        monkeypatch.setattr(GrootPolicy, "_cast_model_parameters_to_fp32", self.cast_to_fp32)

    def _load_config(self, path: str, **overrides: Any) -> SimpleNamespace:
        self.config_overrides = {"path": path, **overrides}
        return SimpleNamespace()

    def _from_config(self, config: object, **kwargs: Any) -> MagicMock:
        self.construction = {**kwargs, "init_skipped": PreTrainedModel.init_weights.__name__ == "empty_func"}
        return self.model


def _create(config: SimpleNamespace) -> object:
    return GrootPolicyFromBaseConfig._create_groot_model(SimpleNamespace(config=config))  # type: ignore[arg-type]


def test_the_model_is_built_from_the_base_config_without_any_base_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    build = _Build(monkeypatch)

    assert _create(_policy_config()) is build.model

    assert build.construction["load_backbone_weights"] is False
    assert build.construction["init_skipped"]  # every weight is overwritten by the strict checkpoint load
    assert build.config_overrides == {
        "path": "/ckpt/pretrained_model/base_model_config",
        "tune_llm": False,
        "tune_visual": True,
        "tune_projector": True,
        "tune_diffusion_model": False,
        "tune_top_llm_layers": 4,
        "use_flash_attention": False,
    }
    build.model.backbone.set_trainable_parameters.assert_called_once_with(
        tune_visual=True, tune_llm=False, tune_top_llm_layers=4
    )
    build.model.action_head.set_trainable_parameters.assert_called_once_with(
        tune_projector=True, tune_diffusion_model=False, tune_vlln=True
    )
    gr00t_policy._tie_unused_qwen_lm_head.assert_called_once_with(build.model.backbone.model)  # type: ignore[attr-defined]
    build.cast_to_fp32.assert_not_called()


def test_set_inference_knobs_and_fp32_reach_the_built_model(monkeypatch: pytest.MonkeyPatch) -> None:
    build = _Build(monkeypatch)

    _create(_policy_config(num_inference_timesteps=8, rtc_ramp_rate=3.0, dtype=torch.float32))

    assert (build.config_overrides["num_inference_timesteps"], build.config_overrides["rtc_ramp_rate"]) == (8, 3.0)
    build.cast_to_fp32.assert_called_once_with(build.model)


class _MixedPrecision(torch.nn.Module):
    """A bf16-built model whose checkpoint keeps a trained head in fp32, with a tied pair like Qwen's lm_head."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        self.head = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        self.tied = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        self.tied.weight = self.head.weight


def test_weights_load_in_the_checkpoint_dtype_not_the_base_config_dtype(tmp_path: Path) -> None:
    saved = _MixedPrecision()
    saved.head.float()
    with torch.no_grad():
        saved.head.weight.fill_(1 + 2**-12)  # rounds to 1.0 in bf16
    model_file = tmp_path / "model.safetensors"
    save_model(saved, str(model_file))

    loaded = GrootPolicyFromBaseConfig._load_as_safetensor(_MixedPrecision(), str(model_file), "cpu", True)

    assert loaded.backbone.weight.dtype == torch.bfloat16
    assert loaded.head.weight.dtype == torch.float32
    assert torch.equal(loaded.head.weight, saved.head.weight)
    assert loaded.tied.weight is loaded.head.weight


def _checkpoint(tmp_path: Path, *, fine_tuned: bool) -> Path:
    model_dir = tmp_path / "pretrained_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"type": "groot", "base_model_path": "/workspace/base_model"}))
    if fine_tuned:
        (model_dir / "model.safetensors").write_bytes(b"")
    return model_dir


def test_a_fine_tuned_checkpoint_loads_strictly_over_its_bundled_base_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_dir = _checkpoint(tmp_path, fine_tuned=True)
    bundled = model_dir / "base_model_config"
    bundled.mkdir()
    for name in BASE_CONFIG_FILES:
        (bundled / name).write_text("{}")
    saved_config = SimpleNamespace(base_model_path="/workspace/base_model")
    monkeypatch.setattr(PreTrainedConfig, "from_pretrained", lambda path: saved_config)
    load = MagicMock()
    monkeypatch.setattr(GrootPolicyFromBaseConfig, "from_pretrained", load)

    load_gr00t_policy(str(model_dir))

    load.assert_called_once_with(str(model_dir), config=saved_config, strict=True)
    assert saved_config.base_model_path == str(bundled)


def test_a_native_gr00t_checkpoint_loads_its_own_weights(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model_dir = _checkpoint(tmp_path, fine_tuned=False)  # bundles no base config: it needs none
    native = MagicMock()
    monkeypatch.setattr(GrootPolicy, "from_pretrained", native)

    load_gr00t_policy(str(model_dir))

    native.assert_called_once_with(str(model_dir))

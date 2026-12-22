"""Load a fine-tuned GR00T checkpoint over its base config alone, never reading the 6.5 GB of base weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from lerobot.configs.policies import PreTrainedConfig  # type: ignore
from lerobot.policies.groot.groot_n1_7 import GR00TN17, GR00TN17Config  # type: ignore
from lerobot.policies.groot.modeling_groot import GrootPolicy, _tie_unused_qwen_lm_head  # type: ignore
from safetensors import safe_open
from transformers.initialization import no_init_weights

from gr00t_base_config import resolve_base_config_dir

_FINE_TUNED_WEIGHTS = "model.safetensors"
_SAFETENSORS_FLOAT_DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}


# Stopgap until a lerobot release ships huggingface/lerobot#4778: it loads fine-tunes weight-free but skips subclasses
class GrootPolicyFromBaseConfig(GrootPolicy):  # type: ignore[misc]
    """A ``GrootPolicy`` whose base model is built from config; the checkpoint supplies every weight."""

    def _create_groot_model(self) -> Any:  # noqa: ANN401
        # Mirrors GrootPolicy._create_groot_model and GR00TN17.from_pretrained (lerobot 0.7.0), minus the weights
        config = self.config
        overrides = {
            "tune_llm": config.tune_llm,
            "tune_visual": config.tune_visual,
            "tune_projector": config.tune_projector,
            "tune_diffusion_model": config.tune_diffusion_model,
            "tune_top_llm_layers": config.tune_top_llm_layers,
            "use_flash_attention": config.use_flash_attention,
        }
        if config.num_inference_timesteps is not None:
            overrides["num_inference_timesteps"] = config.num_inference_timesteps
        if config.rtc_ramp_rate is not None:
            overrides["rtc_ramp_rate"] = config.rtc_ramp_rate
        model_config = GR00TN17Config.from_pretrained(config.base_model_path, **overrides)
        # Random init of ~3B params is wasted work: the strict checkpoint load overwrites all of them
        with no_init_weights():
            model = GR00TN17._from_config(
                model_config, transformers_loading_kwargs={"trust_remote_code": True}, load_backbone_weights=False
            )
        model.backbone.set_trainable_parameters(
            tune_visual=config.tune_visual,
            tune_llm=config.tune_llm,
            tune_top_llm_layers=model.config.tune_top_llm_layers,
        )
        model.action_head.set_trainable_parameters(
            tune_projector=config.tune_projector,
            tune_diffusion_model=config.tune_diffusion_model,
            tune_vlln=config.tune_vlln,
        )
        _tie_unused_qwen_lm_head(model.backbone.model)
        if config.dtype == torch.float32:
            GrootPolicy._cast_model_parameters_to_fp32(model)
        return model

    @classmethod
    def _load_as_safetensor(cls, model: Any, model_file: str, map_location: str, strict: bool) -> Any:  # noqa: ANN401
        # The base config builds every weight in bf16; take each saved dtype so a fp32-trained head isn't rounded
        with safe_open(model_file, framework="pt") as checkpoint:
            saved_dtypes = {key: checkpoint.get_slice(key).get_dtype() for key in checkpoint.keys()}  # noqa: SIM118
        tensors = model.state_dict(keep_vars=True)
        for key, saved_dtype in saved_dtypes.items():
            dtype = _SAFETENSORS_FLOAT_DTYPES.get(saved_dtype)
            if dtype is not None and key in tensors and tensors[key].dtype != dtype:
                tensors[key].data = tensors[key].data.to(dtype)
        return super()._load_as_safetensor(model, model_file, map_location, strict)


def load_gr00t_policy(model_dir: str) -> Any:  # noqa: ANN401
    """Load a GR00T checkpoint: fine-tuned over its base config, native from its own full weights."""
    if not (Path(model_dir) / _FINE_TUNED_WEIGHTS).is_file():
        return GrootPolicy.from_pretrained(model_dir)
    config = PreTrainedConfig.from_pretrained(model_dir)
    config.base_model_path = str(resolve_base_config_dir(Path(model_dir)))
    # strict, so no weight is left uninitialized and a wrong base config fails instead of loading
    return GrootPolicyFromBaseConfig.from_pretrained(model_dir, config=config, strict=True)

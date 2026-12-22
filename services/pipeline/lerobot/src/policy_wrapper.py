"""Adapts a LeRobot ``PreTrainedPolicy`` to the sidecar's PolicyService.

Runs in the sidecar and holds the weights + the policy's own temporal queue. One wrapper per
session; ``policy_type`` selects both the concrete policy (``gr00t``/``pi05``/``act``/…) via its
family loader and the I/O contract that names and sizes its observation/action vectors, so a
single wrapper serves the whole tier without a static per-family renaming block.
"""

from __future__ import annotations

import gc
import os
from typing import Any

from loguru import logger
from numpy.typing import NDArray
from pipeline_configs.policy_contract import (
    load_policy_contract,
    policy_contract_filename,
)
from pipeline_wire import decode_jpeg, from_named_array

from configs.lerobot import (
    LeRobotConfig,
    load_lerobot_config,
)
from policy_loaders import load_policy
from preflight import POST_LOAD, PRE_LOAD, PreflightContext, run_preflight

# Per-model construction knobs that ride in LoadRequest.kwargs and set attributes on policy.config
# rather than being constructor args (their names differ per policy family). Values arrive as strings.
_INT_CONFIG_KWARGS = ("num_inference_steps", "denoising_steps", "n_action_steps")
_STR_CONFIG_KWARGS = ("embodiment_tag",)

_BATCHED_CHUNK_NDIM = 3  # (B, T, D) action chunk before the batch dim is dropped


def _resolve_model_dir(checkpoint_dir: str) -> str:
    """Descend into a nested ``pretrained_model/`` subdir when the model files live there."""
    if os.path.isfile(os.path.join(checkpoint_dir, "config.json")):
        return checkpoint_dir
    nested = os.path.join(checkpoint_dir, "pretrained_model")
    if os.path.isfile(os.path.join(nested, "config.json")):
        return nested
    return checkpoint_dir


def action_chunk(output: Any) -> Any:  # noqa: ANN401
    """The action tensor of ``predict_action_chunk``'s output, bare or in a LeRobot ``PolicyOutput``."""
    import torch  # noqa: PLC0415

    action = output.get("action") if isinstance(output, dict) else output
    if not isinstance(action, torch.Tensor):
        raise TypeError(f"predict_action_chunk returned {type(output).__name__} without an action tensor")
    return action


class LeRobotPolicyWrapper:
    """One loaded LeRobot policy + its pre/post processors, for a single session."""

    def __init__(self, policy_type: str, checkpoint_dir: str, kwargs: dict[str, str]) -> None:
        """Construct the policy from a local checkpoint dir (weights load here).

        Args:
            policy_type: Policy family / contract key (e.g. ``gr00t``, ``pi05``).
            checkpoint_dir: Absolute path to a staged checkpoint dir or a nested ``pretrained_model``
                subdir is auto-detected.
            kwargs: Per-model overrides applied to ``policy.config`` (e.g. ``embodiment_tag``,
                ``num_inference_steps``), all string-valued.
        """
        # Deferred: torch + lerobot are a multi-second import; only pay it when a policy loads.
        import torch  # noqa: PLC0415
        from lerobot.policies.factory import make_pre_post_processors  # type: ignore  # noqa: PLC0415

        config: LeRobotConfig = load_lerobot_config()
        self._device = config.policy.device
        contract = load_policy_contract(policy_contract_filename(policy_type))
        self._contract = contract
        if not contract.instruction_key:
            logger.info(f"contract for {policy_type!r} declares no instruction_key; frames carry no instruction")

        checkpoint_dir = _resolve_model_dir(checkpoint_dir)

        # Pre-flight checks include pre_load, which inspects only config + checkpoint files, and
        # post_load which can also inspect the constructed policy.config
        ctx = PreflightContext(
            policy_type=policy_type,
            checkpoint_dir=checkpoint_dir,
            config=config,
            contract=contract,
        )
        run_preflight(PRE_LOAD, ctx)

        loaded = load_policy(policy_type, checkpoint_dir)
        policy = loaded.policy
        self._apply_config_kwargs(policy.config, kwargs)
        self._policy = policy.to(self._device).eval()

        ctx.policy = self._policy
        run_preflight(POST_LOAD, ctx)

        # Processors own normalization + device placement + any per-family batch assembly (e.g. GR00T
        # slicing the flat state via modality.json). Built from the checkpoint's own stats/config.
        self._preprocess, self._postprocess = make_pre_post_processors(
            policy.config,
            checkpoint_dir,
            preprocessor_overrides=loaded.processor_overrides(self._device),
        )
        self._torch = torch

    @staticmethod
    def _apply_config_kwargs(policy_config: Any, kwargs: dict[str, str]) -> None:  # noqa: ANN401
        """Set recognized per-model overrides on ``policy.config`` (unknown keys are ignored)."""
        for key, value in kwargs.items():
            if key in _INT_CONFIG_KWARGS and hasattr(policy_config, key):
                setattr(policy_config, key, int(value))
            elif key in _STR_CONFIG_KWARGS and hasattr(policy_config, key):
                setattr(policy_config, key, value)
            else:
                logger.warning(f"Ignoring unrecognized load kwarg {key!r} for this policy")

    def reset(self) -> None:
        """Clear the policy's internal temporal action queue."""
        self._policy.reset()
        logger.info("lerobot policy queue reset")

    def _build_frame(
        self,
        state: dict[str, NDArray[Any]],
        images: dict[str, NDArray[Any]],
        instruction: str,
    ) -> dict[str, Any]:
        """Assemble one *unbatched* LeRobot frame; the preprocessor adds the batch dim.

        State is concatenated in contract order into the flat ``observation.state`` the checkpoint's
        ``modality.json`` slices; the contract raises on a missing or mis-sized segment.
        """
        torch = self._torch
        contract = self._contract

        frame: dict[str, Any] = {"observation.state": torch.from_numpy(contract.flatten_state(state))}

        for camera in contract.cameras:
            if camera.policy_key not in images:
                raise KeyError(f"image key {camera.policy_key!r} required by the contract is absent from observation")
            # HWC uint8 RGB -> CHW float [0,1]; processors handle any further resize/normalization.
            chw = torch.from_numpy(images[camera.policy_key]).permute(2, 0, 1).float() / 255.0
            frame[camera.dataset_feature_name] = chw

        if contract.instruction_key:
            frame[contract.instruction_key] = instruction
        return frame

    def predict(
        self,
        state: dict[str, NDArray[Any]],
        images: dict[str, NDArray[Any]],
        instruction: str,
    ) -> dict[str, NDArray[Any]]:
        """Run one prediction; return per-station ``(T, D)`` slices from the raw action chunk."""
        frame = self._build_frame(state, images, instruction)
        batch = self._preprocess(frame)
        with self._torch.inference_mode():
            chunk = action_chunk(self._policy.predict_action_chunk(batch))  # (B, T, D)
        chunk = self._postprocess(chunk)
        arr = chunk.detach().to("cpu").numpy()
        if arr.ndim == _BATCHED_CHUNK_NDIM:  # drop the batch dim -> (T, D)
            arr = arr[0]
        return self._contract.split_action(arr)

    def close(self) -> None:
        """Release the policy and free VRAM (in-process weights don't self-free like a container)."""
        self._policy = None
        self._preprocess = None
        self._postprocess = None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def decode_request_state(state_pb: Any) -> dict[str, NDArray[Any]]:  # noqa: ANN401
    """Decode the proto ``state`` map into named numpy arrays."""
    return {key: from_named_array(pb) for key, pb in state_pb.items()}


def decode_request_images(images_pb: Any) -> dict[str, NDArray[Any]]:  # noqa: ANN401
    """Decode the proto camera frames (JPEG) into named RGB arrays."""
    return {frame.name: decode_jpeg(frame.jpeg) for frame in images_pb}

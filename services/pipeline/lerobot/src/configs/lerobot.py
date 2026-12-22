"""Pydantic config for the LeRobot inference sidecar, loaded from a mounted YAML.

Holds the gRPC bind endpoint, the checkpoints mount, and the policy defaults. Observation/action
naming and widths come from the per-policy contract this sidecar resolves at Load, not from here —
one container serves the whole LeRobot tier, so that wiring cannot be a single static block.
"""

from __future__ import annotations

import os

from pipeline_configs.policy_contract import PolicyContract
from pydantic import BaseModel, Field
from pydantic_yaml import parse_yaml_file_as


class PolicyConfig(BaseModel):
    """Defaults for policy construction; per-model overrides also arrive via ``LoadRequest.kwargs``."""

    device: str = "cuda"


class LeRobotConfig(BaseModel):
    """Top-level LeRobot sidecar configuration."""

    # Loopback: only the inference engine on this host calls it, and gRPC here is unauthenticated
    grpc_endpoint: str = "127.0.0.1:50252"
    # In-container checkpoints mount; Load joins <policy_type>/<ref>
    checkpoints_mount_dir: str = Field(
        default_factory=lambda: os.environ.get("CHECKPOINTS_MOUNT_DIR", "/data/checkpoints")
    )
    # Deployment-provided GR00T ``modality.json```
    modality_path: str = "modality.json"
    policy: PolicyConfig = Field(default_factory=PolicyConfig)

    CONFIG_PATH: str = "config_lerobot.yml"

    @classmethod
    def from_yaml(cls, file_path: str = CONFIG_PATH) -> LeRobotConfig:
        """Load configuration from a YAML file nesting everything under a ``lerobot:`` key."""
        return parse_yaml_file_as(_LeRobotConfigFile, file_path).lerobot


class _LeRobotConfigFile(BaseModel):
    """Wrapper matching the top-level ``lerobot:`` key in the YAML file."""

    lerobot: LeRobotConfig


def load_lerobot_config() -> LeRobotConfig:
    """Load LeRobot sidecar configuration from the mounted YAML file."""
    return LeRobotConfig.from_yaml()


# --- Checkpoint modality.json processing (GR00T) --------------------------------------------------
# NOTE: a modality.json's sub-objects do NOT share a shape — ``state``/``action`` map
# each field to an integer ``{start, end}`` index range into the flat vector, whereas
# ``video``/``annotation`` map to a ``{original_key}`` string rename (and ``annotation`` entries may
# be empty, e.g. ``human.validity``). They are modeled as distinct types below.


class ModalitySlice(BaseModel):
    """A ``[start, end)`` index range of one field within the flat state/action vector."""

    start: int
    end: int

    @property
    def width(self) -> int:
        """Number of vector elements this field occupies."""
        return self.end - self.start


class ModalityKey(BaseModel):
    """A ``video``/``annotation`` entry renaming a source key; may be empty (no ``original_key``)."""

    original_key: str | None = None


class Modality(BaseModel):
    """Parsed GR00T ``modality.json``.

    ``state``/``action`` are index ranges into the flat vectors; ``video``/``annotation`` are key
    remaps. Only ``state`` and ``video`` are load-bearing for the observation pre-flight check.
    """

    state: dict[str, ModalitySlice] = Field(default_factory=dict)
    action: dict[str, ModalitySlice] = Field(default_factory=dict)
    video: dict[str, ModalityKey] = Field(default_factory=dict)
    annotation: dict[str, ModalityKey] = Field(default_factory=dict)


def load_modality_file(path: str) -> Modality | None:
    """Load a ``modality.json`` from an explicit file path; ``None`` when the file is absent."""
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return Modality.model_validate_json(f.read())


def load_modality(checkpoint_dir: str) -> Modality | None:
    """Load a checkpoint-local ``modality.json`` if present.

    Returns ``None`` when the file is absent — GR00T checkpoints usually do NOT ship one (the
    per-field slicing is a deployment/embodiment artifact), so the sidecar's resolution falls back to
    the deployment copy (see ``preflight``).
    """
    return load_modality_file(os.path.join(checkpoint_dir, "modality.json"))


# --- Checkpoint config.json (authoritative flat dims / image keys) --------------------------------
# Every checkpoint trained with LeRobot ships a ``config.json`` describing the flat features the model
# actually consumes: ``input_features``'s ``observation.state`` shape and ``output_features``'s ``action``
# shape are the ground-truth vector widths, and the visual input_features are the image keys.
# A checkpoint trained with other tooling may omit these features.


# a channel axis is at most RGBA-wide, which is what tells (c, h, w) from (h, w, c) apart
_MAX_IMAGE_CHANNELS = 4
_IMAGE_SHAPE_DIMS = 3


class CheckpointFeature(BaseModel):
    """One ``input_features``/``output_features`` entry from a checkpoint ``config.json``."""

    type: str = ""
    shape: list[int] = Field(default_factory=list)

    @property
    def image_hw(self) -> tuple[int, int] | None:
        """Frame ``(height, width)`` this feature was trained on, or ``None`` if the shape isn't a frame.

        LeRobot writes a visual feature channel-first, but a dataset whose channel axis is unnamed keeps
        the recorded ``(h, w, c)``, so the channel axis is located by its width
        """
        if len(self.shape) != _IMAGE_SHAPE_DIMS:
            return None
        if self.shape[0] <= _MAX_IMAGE_CHANNELS:
            return self.shape[1], self.shape[2]
        return self.shape[0], self.shape[1]


class CheckpointConfig(BaseModel):
    """The load-bearing subset of a checkpoint's ``config.json`` (extra keys ignored)."""

    input_features: dict[str, CheckpointFeature] = Field(default_factory=dict)
    output_features: dict[str, CheckpointFeature] = Field(default_factory=dict)

    @property
    def state_dim(self) -> int | None:
        """Flat ``observation.state`` width the model expects, if declared."""
        feat = self.input_features.get("observation.state")
        return feat.shape[0] if feat and feat.shape else None

    @property
    def action_dim(self) -> int | None:
        """Flat ``action`` width the model emits, if declared."""
        feat = self.output_features.get("action")
        return feat.shape[0] if feat and feat.shape else None

    @property
    def image_feature_keys(self) -> set[str]:
        """The VISUAL input-feature keys (e.g. ``observation.images.head``)."""
        return {key for key, feat in self.input_features.items() if feat.type == "VISUAL"}


def load_checkpoint_config(checkpoint_dir: str) -> CheckpointConfig | None:
    """Load a checkpoint's ``config.json`` if present; ``None`` when absent."""
    path = os.path.join(checkpoint_dir, "config.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return CheckpointConfig.model_validate_json(f.read())


def validate_contract_against_checkpoint_config(contract: PolicyContract, ckpt: CheckpointConfig) -> None:
    """Raise at Load if the contract's flat layout disagrees with the checkpoint's config.json.

    The checkpoint's ``config.json`` is authoritative for the flat state/action widths and for each
    camera's key and frame geometry, so this validates the contract's declared totals and cameras
    against them for any policy. Each sub-check is skipped when the checkpoint config omits that piece.

    Args:
        contract: The contract of the policy being loaded.
        ckpt: The checkpoint's parsed ``config.json``.
    """
    state_dim = ckpt.state_dim
    if state_dim is not None and contract.state_width != state_dim:
        raise ValueError(
            f"the contract supplies a {contract.state_width}-dim observation.state but the checkpoint's "
            f"config.json expects {state_dim}-dim; align the contract's state segments with the weights "
            f"(or use a checkpoint trained on the {contract.state_width}-dim state)"
        )

    action_dim = ckpt.action_dim
    if action_dim is not None and contract.action_width != action_dim:
        raise ValueError(
            f"the contract splits a {contract.action_width}-dim action but the checkpoint's config.json "
            f"emits {action_dim}-dim; align the contract's action segments with the weights (or use a "
            f"checkpoint trained on the {contract.action_width}-dim action)"
        )

    ckpt_image_keys = ckpt.image_feature_keys
    if ckpt_image_keys:
        for camera in contract.cameras:
            key = camera.dataset_feature_name
            if key not in ckpt_image_keys:
                raise ValueError(
                    f"the contract declares camera {camera.policy_key!r} ({key}), which is not an image "
                    f"input_feature of the checkpoint's config.json ({sorted(ckpt_image_keys)}); fix "
                    f"the contract or use a checkpoint with that camera"
                )
            # Contract's frame geometry must match the checkpoint's training dataset
            trained_hw = ckpt.input_features[key].image_hw
            if trained_hw is not None and trained_hw != (camera.height, camera.width):
                raise ValueError(
                    f"the contract feeds camera {camera.policy_key!r} at {camera.width}x{camera.height} but "
                    f"the checkpoint's config.json was trained on {trained_hw[1]}x{trained_hw[0]}; align the "
                    f"contract's shape with the weights (or use a checkpoint trained on this geometry)"
                )


def validate_observation_against_modality(
    contract: PolicyContract,
    modality: Modality,
    ckpt_image_keys: set[str] | None = None,
) -> None:
    """Raise at Load if the assembled ``observation.state`` / camera keys mis-slice the checkpoint.

    The wrapper concatenates state segments in contract order and GR00T slices the result by
    ``modality.json`` ``[start, end)``; a segment off its slice feeds the policy shifted state, so a
    mismatched order/width/total raises. Cameras must appear in ``modality.video``, whose keys are the
    bare model-side names the contract's ``policy_key`` already carries.

    Args:
        contract: The contract of the policy being loaded.
        modality: The checkpoint's parsed ``modality.json``.
        ckpt_image_keys: checkpoint ``config.json`` image keys; empty/None (other tooling) skips the
            remap check.
    """
    # Spans come from the contract itself, so this validates the very layout flatten_state assembles
    for policy_key, span in contract.state_slices.items():
        if policy_key not in modality.state:
            raise ValueError(
                f"state slice {policy_key!r} is not declared in the "
                f"checkpoint's modality.json state ({sorted(modality.state)})"
            )
        declared = modality.state[policy_key]
        if (declared.start, declared.end) != (span.start, span.stop):
            raise ValueError(
                f"state slice {policy_key!r} occupies modality.json [{declared.start}, {declared.end}) but the "
                f"contract places it at [{span.start}, {span.stop}); the flat "
                f"observation.state would mis-slice (fix the contract's segment order/widths or the checkpoint)"
            )

    modality_dim = max((declared.end for declared in modality.state.values()), default=0)
    if modality_dim != contract.state_width:
        raise ValueError(
            f"the contract supplies a {contract.state_width}-dim observation.state but the checkpoint's "
            f"modality.json declares {modality_dim}-dim; add the missing state segments to the contract "
            f"(listed in modality order) or use a checkpoint fine-tuned on the {contract.state_width}-dim modality"
        )

    if not modality.video:
        return
    for camera in contract.cameras:
        if camera.policy_key not in modality.video:
            raise ValueError(
                f"camera {camera.policy_key!r} declared by the contract is not in the "
                f"checkpoint's modality.json video ({sorted(modality.video)})"
            )
        # The remap target must be a real image feature of these weights; a stale modality.json would
        # otherwise hand GR00T's processor a camera the checkpoint never had.
        original_key = modality.video[camera.policy_key].original_key
        if ckpt_image_keys and original_key and original_key not in ckpt_image_keys:
            raise ValueError(
                f"modality.json video maps {camera.policy_key!r} to {original_key!r}, which is not an image "
                f"input_feature of the checkpoint's config.json ({sorted(ckpt_image_keys)}); the "
                f"modality.json is stale for this checkpoint"
            )


def validate_action_against_modality(contract: PolicyContract, modality: Modality) -> None:
    """Raise at Load if the flat action the sidecar *splits* would mis-slice the checkpoint.

    Return-path mirror of ``validate_observation_against_modality``: ``PolicyContract.split_action`` cuts the policy's
    flat action positionally in contract order, so the layout must reproduce ``modality.json``
    ``action`` ``[start, end)`` exactly or the follower gets shifted commands. A checkpoint with no
    ``action`` block is skipped.

    Args:
        contract: The contract of the policy being loaded.
        modality: The checkpoint's parsed ``modality.json``.
    """
    if not modality.action:
        return

    for policy_key, span in contract.action_slices.items():
        if policy_key not in modality.action:
            raise ValueError(
                f"action slice {policy_key!r} is not declared in the "
                f"checkpoint's modality.json action ({sorted(modality.action)})"
            )
        declared = modality.action[policy_key]
        if (declared.start, declared.end) != (span.start, span.stop):
            raise ValueError(
                f"action slice {policy_key!r} occupies modality.json [{declared.start}, {declared.end}) but the "
                f"contract places it at [{span.start}, {span.stop}); the flat "
                f"action vector would mis-slice (fix the contract's segment order/widths or the checkpoint)"
            )

    modality_dim = max((declared.end for declared in modality.action.values()), default=0)
    if modality_dim != contract.action_width:
        raise ValueError(
            f"the contract splits a {contract.action_width}-dim action but the checkpoint's modality.json declares "
            f"{modality_dim}-dim; align the contract's action segment order/widths with the "
            f"modality, or use a checkpoint whose action modality matches the {contract.action_width}-dim layout"
        )

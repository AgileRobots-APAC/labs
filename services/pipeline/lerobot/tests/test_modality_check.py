"""Pre-flight: observation- and action-space vs the checkpoint's modality.json / config.json.

Pure config-level checks — no torch/lerobot import or weights. Covers the modality.json parser
(whose sub-objects have different shapes: state=int ranges, video=string remaps, annotation may be
empty) and the validators that raise when the flat vectors the sidecar assembles
(observation.state) or splits (action) would mis-slice against the checkpoint's declared layout.

The layout under test is the policy contract's: segment order is the concat order and each
``policy_key`` is both the modality slice name and the model-side camera name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pipeline_configs.policy_contract import PolicyContract

from configs.lerobot import (
    CheckpointConfig,
    Modality,
    load_checkpoint_config,
    load_modality,
    validate_action_against_modality,
    validate_contract_against_checkpoint_config,
    validate_observation_against_modality,
)

FR3_JOINTS = [f"fr3_joint{index}" for index in range(1, 8)]

# A 16-dim positions-only layout: the four segments a fine-tune on our observation space would use.
_POSITIONS_ONLY = [
    ("left_arm_position", FR3_JOINTS),
    ("left_gripper_position", ["knuckle"]),
    ("right_arm_position", FR3_JOINTS),
    ("right_gripper_position", ["knuckle"]),
]


def _joint_segment(policy_key: str, element_names: list[str]) -> dict[str, Any]:
    return {
        "policy_key": policy_key,
        "topic": f"/{policy_key}",
        "message_type": "sensor_msgs/JointState",
        "field": "position",
        "element_names": element_names,
    }


def _contract(
    state: list[tuple[str, list[str]]] | None = None,
    cameras: list[str] | None = None,
    action: list[tuple[str, list[str]]] | None = None,
) -> PolicyContract:
    """Build a minimal contract from (policy_key, element_names) pairs; widths follow the names."""
    return PolicyContract.model_validate(
        {
            "version": 1,
            "policy": {"control_rate_hz": 20, "dtype": "float32"},
            "action_buffer": {"chunk_size": 16, "overlap": 8},
            "cameras": [
                {
                    "policy_key": key,
                    "topic": f"/{key}/image_raw",
                    "shape": [480, 640, 3],
                    "resize": False,
                }
                for key in (cameras or [])
            ],
            "state": [_joint_segment(key, names) for key, names in (state or [])],
            "action": [_joint_segment(key, names) for key, names in (action or [])],
        }
    )


def _positions_only_modality() -> Modality:
    """A 16-dim positions-only modality that a fine-tune on our observation space would ship."""
    return Modality.model_validate(
        {
            "state": {
                "left_arm_position": {"start": 0, "end": 7},
                "left_gripper_position": {"start": 7, "end": 8},
                "right_arm_position": {"start": 8, "end": 15},
                "right_gripper_position": {"start": 15, "end": 16},
            },
            "video": {"head": {"original_key": "observation.images.head"}},
        }
    )


def test_parses_heterogeneous_modality_types(tmp_path: Path) -> None:
    """state -> int ranges, video -> string remaps, annotation entries may be empty."""
    (tmp_path / "modality.json").write_text(
        '{"state": {"left_arm_position": {"start": 0, "end": 7}, '
        '"right_arm_external_wrench": {"start": 50, "end": 56}}, '
        '"video": {"head": {"original_key": "observation.images.head"}}, '
        '"annotation": {"human.validity": {}}}'
    )
    modality = load_modality(str(tmp_path))
    assert modality is not None
    assert modality.state["left_arm_position"].width == 7
    assert modality.state["right_arm_external_wrench"].end == 56
    assert modality.video["head"].original_key == "observation.images.head"
    # human.validity ships as an empty object: original_key defaults to None, no parse error.
    assert modality.annotation["human.validity"].original_key is None


def test_missing_modality_file_returns_none(tmp_path: Path) -> None:
    """No modality.json (e.g. a pi05 checkpoint) skips the check rather than erroring."""
    assert load_modality(str(tmp_path)) is None


def test_matching_layout_passes() -> None:
    """A contract whose segment order + widths reproduce the declared slices exactly is accepted."""
    validate_observation_against_modality(
        _contract(state=_POSITIONS_ONLY, cameras=["head"]), _positions_only_modality()
    )


def test_interleaved_modality_mismatch_is_rejected() -> None:
    """A 16-dim positions-only contract vs a 56-dim modality that interleaves velocity/torque.

    There ``left_gripper_position`` sits at [14, 15); our positions-only layout would place it at
    [7, 8) — caught as a mis-slice rather than silently feeding the policy a shifted vector.
    """
    modality = Modality.model_validate(
        {
            "state": {
                "left_arm_position": {"start": 0, "end": 7},
                "left_arm_velocity": {"start": 7, "end": 14},
                "left_gripper_position": {"start": 14, "end": 15},
                "right_arm_position": {"start": 15, "end": 22},
                "right_gripper_position": {"start": 22, "end": 23},
            }
        }
    )
    with pytest.raises(ValueError, match=r"left_gripper_position.*\[14, 15\).*would mis-slice"):
        validate_observation_against_modality(_contract(state=_POSITIONS_ONLY), modality)


def test_underfilled_total_state_is_rejected() -> None:
    """Slices that all land correctly but leave the declared state short fail on the total dim."""
    # All four segments sit at their declared [start, end), but the modality declares a trailing
    # 40-dim block (e.g. velocity/torque) the contract never supplies -> 16-dim vs 56-dim.
    modality = Modality.model_validate(
        {
            "state": {
                "left_arm_position": {"start": 0, "end": 7},
                "left_gripper_position": {"start": 7, "end": 8},
                "right_arm_position": {"start": 8, "end": 15},
                "right_gripper_position": {"start": 15, "end": 16},
                "extra_sensors": {"start": 16, "end": 56},
            }
        }
    )
    with pytest.raises(ValueError, match=r"16-dim observation\.state.*declares 56-dim"):
        validate_observation_against_modality(_contract(state=_POSITIONS_ONLY), modality)


def test_wrong_order_mis_slices() -> None:
    """A segment placed off its declared [start, end) fails loud instead of shifting the vector."""
    swapped = [_POSITIONS_ONLY[1], _POSITIONS_ONLY[0], *_POSITIONS_ONLY[2:]]
    with pytest.raises(ValueError, match="would mis-slice"):
        validate_observation_against_modality(_contract(state=swapped), _positions_only_modality())


def test_unknown_slice_name_is_rejected() -> None:
    """A contract state key with no matching modality.json state slice fails loud."""
    renamed = [("left_arm_velocity", FR3_JOINTS), *_POSITIONS_ONLY[1:]]
    with pytest.raises(ValueError, match=r"not declared in the checkpoint's modality\.json state"):
        validate_observation_against_modality(_contract(state=renamed), _positions_only_modality())


def test_unknown_image_key_is_rejected() -> None:
    """A contract camera absent from modality.json video fails loud."""
    with pytest.raises(ValueError, match=r"not in the checkpoint's modality\.json video"):
        validate_observation_against_modality(
            _contract(state=_POSITIONS_ONLY, cameras=["wrist_left"]),
            _positions_only_modality(),
        )


# --- action-space (return path) -------------------------------------------------------------------
# Symmetric with the state checks above: the sidecar splits the policy's flat action positionally in
# contract order, so the layout must reproduce modality.json's ``action`` [start, end) ranges or the
# follower gets shifted commands.


def _action_modality() -> Modality:
    """A 16-dim action modality mirroring the shipped checkpoint's ``action`` block."""
    return Modality.model_validate(
        {
            "action": {
                "left_arm_position": {"start": 0, "end": 7},
                "left_gripper_position": {"start": 7, "end": 8},
                "right_arm_position": {"start": 8, "end": 15},
                "right_gripper_position": {"start": 15, "end": 16},
            }
        }
    )


def test_matching_action_layout_passes() -> None:
    """A contract order + widths that reproduce the declared action slices exactly is accepted."""
    validate_action_against_modality(_contract(action=_POSITIONS_ONLY), _action_modality())


def test_action_wrong_order_mis_slices() -> None:
    """An action segment placed off its declared [start, end) fails loud instead of shifting."""
    swapped = [_POSITIONS_ONLY[1], _POSITIONS_ONLY[0], *_POSITIONS_ONLY[2:]]
    with pytest.raises(ValueError, match="would mis-slice"):
        validate_action_against_modality(_contract(action=swapped), _action_modality())


def test_action_unknown_slice_name_is_rejected() -> None:
    """A contract action key with no matching modality.json action slice fails loud."""
    renamed = [("left_arm_velocity", FR3_JOINTS), *_POSITIONS_ONLY[1:]]
    with pytest.raises(ValueError, match=r"not declared in the checkpoint's modality\.json action"):
        validate_action_against_modality(_contract(action=renamed), _action_modality())


def test_action_underfilled_total_is_rejected() -> None:
    """Slices that all land correctly but leave the declared action short fail on the total dim."""
    modality = Modality.model_validate(
        {
            "action": {
                "left_arm_position": {"start": 0, "end": 7},
                "left_gripper_position": {"start": 7, "end": 8},
                "right_arm_position": {"start": 8, "end": 15},
                "right_gripper_position": {"start": 15, "end": 16},
                "extra_actuators": {"start": 16, "end": 56},
            }
        }
    )
    with pytest.raises(ValueError, match=r"splits a 16-dim action.*declares 56-dim"):
        validate_action_against_modality(_contract(action=_POSITIONS_ONLY), modality)


def test_no_action_block_is_skipped() -> None:
    """A checkpoint that declares no action block is skipped (nothing to validate), not rejected."""
    # _positions_only_modality ships only state + video; a bogus action contract must NOT raise.
    validate_action_against_modality(_contract(action=[("bogus", ["a"])]), _positions_only_modality())


# --- modality.json video remap vs checkpoint config.json image features ---------------------------
# The referenced modality.video entries must remap (their ``original_key``) to real image features of
# the WEIGHTS (config.json); a stale remap would feed GR00T's processor a camera the checkpoint never
# had. This folds into the observation check, so only the cameras the contract actually uses are
# validated (flat-dim staleness is already caught by the contract vs config.json check).


def _stale_video_modality() -> Modality:
    """The positions-only layout, but the head camera remaps to an image these weights don't have."""
    return Modality.model_validate(
        {
            "state": {
                "left_arm_position": {"start": 0, "end": 7},
                "left_gripper_position": {"start": 7, "end": 8},
                "right_arm_position": {"start": 8, "end": 15},
                "right_gripper_position": {"start": 15, "end": 16},
            },
            "video": {"head": {"original_key": "observation.images.exterior"}},
        }
    )


def test_matching_video_original_key_passes() -> None:
    """A referenced video remap whose original_key is a real checkpoint image feature is accepted."""
    validate_observation_against_modality(
        _contract(state=_POSITIONS_ONLY, cameras=["head"]),
        _positions_only_modality(),
        {"observation.images.head"},
    )


def test_stale_video_original_key_is_rejected() -> None:
    """A referenced video remap targeting an image absent from the checkpoint's config.json fails."""
    with pytest.raises(ValueError, match=r"observation.images.exterior.*stale"):
        validate_observation_against_modality(
            _contract(state=_POSITIONS_ONLY, cameras=["head"]),
            _stale_video_modality(),
            {"observation.images.head"},
        )


def test_video_original_key_unchecked_without_ckpt_image_keys() -> None:
    """No checkpoint config.json image keys (other tooling) -> the remap target is not validated."""
    validate_observation_against_modality(
        _contract(state=_POSITIONS_ONLY, cameras=["head"]), _stale_video_modality()
    )  # no raise


def test_load_checkpoint_config_missing_returns_none(tmp_path: Path) -> None:
    """A checkpoint dir with no config.json yields None (the config.json checks are then skipped)."""
    assert load_checkpoint_config(str(tmp_path)) is None


def test_load_checkpoint_config_parses_shipped(tmp_path: Path) -> None:
    """The config.json parser extracts flat dims + image keys, ignoring the many extra fields."""
    (tmp_path / "config.json").write_text(
        '{"type": "groot", "use_amp": false, "chunk_size": 16, '
        '"input_features": {"observation.state": {"type": "STATE", "shape": [56]}, '
        '"observation.images.head": {"type": "VISUAL", "shape": [3, 480, 640]}}, '
        '"output_features": {"action": {"type": "ACTION", "shape": [16]}}}'
    )
    ckpt = load_checkpoint_config(str(tmp_path))
    assert ckpt is not None
    assert ckpt.state_dim == 56
    assert ckpt.action_dim == 16
    assert ckpt.image_feature_keys == {"observation.images.head"}


# --- contract vs checkpoint config.json (model-independent) ---------------------------------------
# The checkpoint's own config.json is authoritative for the flat widths + image keys the WEIGHTS use;
# validate_contract_against_checkpoint_config validates the contract against it for ANY policy — not
# just GR00T — skipping pieces the config.json omits (a checkpoint trained with other tooling).


def _full_contract() -> PolicyContract:
    """A 16-dim state + action contract with one camera."""
    return _contract(state=_POSITIONS_ONLY, cameras=["head"], action=_POSITIONS_ONLY)


def test_contract_matches_checkpoint_config() -> None:
    """A contract whose flat dims + image key match the checkpoint's config.json is accepted."""
    ckpt = CheckpointConfig.model_validate(
        {
            "input_features": {
                "observation.state": {"type": "STATE", "shape": [16]},
                "observation.images.head": {"type": "VISUAL", "shape": [3, 480, 640]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [16]}},
        }
    )
    validate_contract_against_checkpoint_config(_full_contract(), ckpt)


def test_contract_state_dim_mismatch_is_rejected() -> None:
    """A 16-dim contract state vs a checkpoint config.json expecting 56-dim fails loud."""
    ckpt = CheckpointConfig.model_validate({"input_features": {"observation.state": {"type": "STATE", "shape": [56]}}})
    with pytest.raises(ValueError, match=r"16-dim observation.state.*expects 56-dim"):
        validate_contract_against_checkpoint_config(_full_contract(), ckpt)


def test_contract_action_dim_mismatch_is_rejected() -> None:
    """A 16-dim contract action vs a checkpoint config.json emitting 32-dim fails loud."""
    ckpt = CheckpointConfig.model_validate({"output_features": {"action": {"type": "ACTION", "shape": [32]}}})
    with pytest.raises(ValueError, match=r"16-dim action.*emits 32-dim"):
        validate_contract_against_checkpoint_config(_full_contract(), ckpt)


def test_contract_unknown_image_key_is_rejected() -> None:
    """A contract camera absent from the checkpoint's image input_features fails loud."""
    ckpt = CheckpointConfig.model_validate(
        {
            "input_features": {
                "observation.images.wrist_left": {
                    "type": "VISUAL",
                    "shape": [3, 480, 640],
                }
            }
        }
    )
    with pytest.raises(ValueError, match=r"observation.images.head.*not an image input_feature"):
        validate_contract_against_checkpoint_config(_full_contract(), ckpt)


def test_contract_camera_geometry_mismatch_is_rejected() -> None:
    """A contract feeding HD720 frames to weights trained on 640x480 ones fails loud."""
    ckpt = CheckpointConfig.model_validate(
        {"input_features": {"observation.images.head": {"type": "VISUAL", "shape": [3, 720, 1280]}}}
    )
    with pytest.raises(ValueError, match=r"camera 'head' at 640x480.*trained on 1280x720"):
        validate_contract_against_checkpoint_config(_full_contract(), ckpt)


def test_contract_camera_geometry_reads_a_channel_last_shape() -> None:
    """A checkpoint that kept the recorded (h, w, c) order is read as the same geometry, not rejected."""
    ckpt = CheckpointConfig.model_validate(
        {"input_features": {"observation.images.head": {"type": "VISUAL", "shape": [480, 640, 3]}}}
    )
    validate_contract_against_checkpoint_config(_full_contract(), ckpt)  # no raise


def test_non_frame_visual_shape_skips_the_geometry_check() -> None:
    """A VISUAL feature whose shape is not a frame (other tooling) validates vacuously rather than raising."""
    ckpt = CheckpointConfig.model_validate(
        {"input_features": {"observation.images.head": {"type": "VISUAL", "shape": [480, 640]}}}
    )
    validate_contract_against_checkpoint_config(_full_contract(), ckpt)  # no raise


def test_contract_skips_undeclared_pieces() -> None:
    """A checkpoint config.json declaring no features (e.g. other tooling) validates vacuously."""
    validate_contract_against_checkpoint_config(_full_contract(), CheckpointConfig())  # no raise

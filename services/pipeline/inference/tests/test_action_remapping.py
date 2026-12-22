"""Action remapping: model action keys -> follower-topic commands, driven only by the contract.

Pins the inference-only wiring: each contract action segment becomes one command carrying the right
topic and message type, and an action key the policy failed to produce raises rather than publishing
a stale/absent value.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pipeline_configs.policy_contract import PolicySegment
from pipeline_configs.ros_messages import ROSMessageType

from adapters.action_remapping import ActionRemapping
from models.observation import Action

FR3_JOINTS = [f"fr3_joint{index}" for index in range(1, 8)]


def _segment(**overrides: Any) -> PolicySegment:
    return PolicySegment.model_validate({"policy_key": "k", "topic": "/t"} | overrides)


_OUTPUTS = (
    _segment(
        policy_key="left_arm",
        topic="/left/arm",
        message_type="sensor_msgs/JointState",
        field="position",
        element_names=FR3_JOINTS,
    ),
    _segment(policy_key="left_gripper", topic="/left/grip", message_type="std_msgs/Float32"),
)


def test_transform_maps_each_segment_to_a_command() -> None:
    """Topic and message type are carried straight from the contract, values from the action."""
    action = Action(values={"left_arm": np.zeros(7), "left_gripper": np.array([0.5])})

    commands = ActionRemapping(_OUTPUTS).transform(action)

    by_topic = {command.topic: command for command in commands}
    assert by_topic["/left/arm"].message_type is ROSMessageType.JOINT_STATE
    assert by_topic["/left/arm"].values.shape == (7,)
    assert by_topic["/left/grip"].message_type is ROSMessageType.FLOAT32


def test_missing_policy_key_raises() -> None:
    """A contract action segment with no matching action key must fail fast."""
    action = Action(values={"left_arm": np.zeros(7)})  # no left_gripper
    with pytest.raises(KeyError):
        ActionRemapping(_OUTPUTS).transform(action)


def test_wrong_width_action_raises() -> None:
    """A model output whose width drifts from the contract must not reach the follower."""
    action = Action(values={"left_arm": np.zeros(6), "left_gripper": np.array([0.5])})  # arm width=7
    with pytest.raises(ValueError, match="expected 7"):
        ActionRemapping(_OUTPUTS).transform(action)

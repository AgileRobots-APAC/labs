import copy
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from loguru import logger
from pipeline_configs import PolicyContract

from episode_extraction.policy_manifest import PolicyManifest
from models.observation import Observation
from models.observation_action import ObservationAction
from models.observation_image import ObservationImage
from models.observation_state import ObservationState

DEPLOYMENT_CONTRACT = Path(__file__).parents[4] / "deployments/fr3_duo_example/config_contract_gr00t.yml"

# two state segments share /arm/joint_states, which is what makes a topic-keyed layout impossible
CONTRACT_DATA: dict[str, Any] = {
    "version": 1,
    "policy": {"control_rate_hz": 20, "dtype": "float32"},
    "action_buffer": {"chunk_size": 16, "overlap": 8},
    "cameras": [
        {"policy_key": "head", "topic": "/head/zed_node/rgb/image_rect_color", "shape": [480, 640, 3], "resize": True},
        {"policy_key": "wrist", "topic": "/wrist/camera/color/image_raw", "shape": [480, 640, 3], "resize": False},
    ],
    "state": [
        {
            "policy_key": "arm_position",
            "topic": "/arm/joint_states",
            "message_type": "sensor_msgs/JointState",
            "field": "position",
            "element_names": ["joint1", "joint2"],
        },
        {
            "policy_key": "arm_velocity",
            "topic": "/arm/joint_states",
            "message_type": "sensor_msgs/JointState",
            "field": "velocity",
            "element_names": ["joint1", "joint2"],
        },
        {
            "policy_key": "arm_wrench",
            "topic": "/arm/external_wrench",
            "message_type": "geometry_msgs/WrenchStamped",
        },
    ],
    "action": [
        {
            "policy_key": "arm",
            "topic": "/follower/joint_states",
            "message_type": "sensor_msgs/JointState",
            "field": "position",
            "element_names": ["joint1", "joint2"],
        },
        {"policy_key": "gripper", "topic": "/follower/gripper/target", "message_type": "std_msgs/Float32"},
    ],
    "annotations": [
        {"policy_key": "human.action.task_description", "original_key": "task_index"},
        {"policy_key": "human.validity"},
    ],
}

PERIOD_NS = 50_000_000
START_NS = 1_700_000_000_000_000_000


def synthetic_observation(index: int) -> Observation:
    """Frame ``index`` in CONTRACT_DATA's layout, every value derived from it so it can be traced back."""
    timestamp_ns = START_NS + index * PERIOD_NS

    def image(value: int) -> ObservationImage:
        return ObservationImage(
            image=np.full((480, 640, 3), value, dtype=np.uint8),
            width=640,
            height=480,
            original_timestamp_ns=timestamp_ns,
            sync_timestamp_ns=timestamp_ns,
            time_diff_ms=0.0,
        )

    state = {
        "arm_wrench": [float(index)] * 6,
        "arm_velocity": [10.0 * index, 20.0 * index],
        "arm_position": [float(index), float(index) + 0.5],
    }
    action = {"gripper": [float(index)], "arm": [100.0 + index, 200.0 + index]}
    return Observation(
        timestamp_ns=timestamp_ns,
        frame_index=index,
        episode_index=0,
        image={"wrist": image((index + 100) % 256), "head": image(index % 256)},
        state={
            key: ObservationState(timestamp_ns=timestamp_ns, values=values, names=[]) for key, values in state.items()
        },
        action={
            key: ObservationAction(timestamp_ns=timestamp_ns, values=values, names=[]) for key, values in action.items()
        },
    )


@pytest.fixture
def warnings_log() -> Iterator[list[str]]:
    """Warnings emitted during the test; loguru bypasses the stdlib logging caplog hooks into."""
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
    yield messages
    logger.remove(sink_id)


@pytest.fixture(scope="session")
def contract_data() -> dict[str, Any]:
    return copy.deepcopy(CONTRACT_DATA)


@pytest.fixture
def editable_contract_data() -> dict[str, Any]:
    """A copy one test may mutate, unlike the session-shared ``contract_data``."""
    return copy.deepcopy(CONTRACT_DATA)


def write_contract(directory: Path, contract_data: dict[str, Any]) -> Path:
    """Writes a policy contract fixture to `directory/contract.yml` and returns its path."""
    contract_path = directory / "contract.yml"
    contract_path.write_text(yaml.safe_dump(contract_data))
    return contract_path


@pytest.fixture
def contract() -> PolicyContract:
    return PolicyContract.model_validate(CONTRACT_DATA)


@pytest.fixture
def manifest(contract: PolicyContract) -> PolicyManifest:
    return PolicyManifest.from_contract(contract)


@pytest.fixture
def deployment_manifest() -> PolicyManifest:
    return PolicyManifest.from_contract(PolicyContract.from_yaml(DEPLOYMENT_CONTRACT))

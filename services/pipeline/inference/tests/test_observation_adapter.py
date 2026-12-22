"""Observation adapter: station topics -> model named arrays, driven only by the policy contract.

The one behaviour worth pinning: camera/proprio naming is the contract's ``policy_key`` (already the
model's own key, so the sidecar needs no renaming), and a missing or wrong-width source topic fails
loudly rather than emitting a bad observation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pipeline_configs.policy_contract import CameraSegment, PolicySegment

from adapters.observation_adapter import ObservationAdapter, RawObservation

FR3_JOINTS = [f"fr3_joint{index}" for index in range(1, 8)]


def _camera(**overrides: Any) -> CameraSegment:
    defaults = {
        "policy_key": "head_camera",
        "topic": "/head/rgb",
        "shape": [480, 640, 3],
        "resize": False,
    }
    return CameraSegment.model_validate(defaults | overrides)


def _state(**overrides: Any) -> PolicySegment:
    defaults = {
        "policy_key": "left_arm",
        "topic": "/left/js",
        "message_type": "sensor_msgs/JointState",
    }
    return PolicySegment.model_validate(defaults | overrides)


_CAMERAS = (_camera(),)
_STATE = (
    _state(policy_key="left_arm", field="position", element_names=FR3_JOINTS),
    _state(
        policy_key="left_gripper",
        topic="/left/grip",
        field="position",
        element_names=["knuckle"],
    ),
)


def test_transform_keys_output_by_policy_key() -> None:
    """State and camera arrays come out under the contract's model-side keys."""
    raw = RawObservation(
        state={
            ("/left/js", "position"): np.arange(7, dtype=np.float32),
            ("/left/grip", "position"): np.array([0.42], dtype=np.float32),
        },
        images={"/head/rgb": np.zeros((480, 640, 3), dtype=np.uint8)},
        instruction="pick up the block",
    )

    obs = ObservationAdapter(_CAMERAS, _STATE).transform(raw)

    assert set(obs.state) == {"left_arm", "left_gripper"}
    assert obs.state["left_arm"].shape == (7,)
    np.testing.assert_allclose(obs.state["left_gripper"], [0.42])  # float32 tolerance
    assert "head_camera" in obs.images  # keyed by policy_key, not the raw topic
    assert obs.instruction == "pick up the block"


def test_camera_resize_letterboxes_to_the_contract_shape() -> None:
    """``resize: true`` letterboxes the frame into the [height, width] the policy was trained on.

    The padding must land where dataset-builder's ffmpeg pad put it, or the policy is served a frame
    whose content sits somewhere it never saw: HD720 into 4:3 is 640x360 centred, 60 black rows either side
    """
    cameras = (_camera(shape=[480, 640, 3], resize=True),)
    raw = RawObservation(images={"/head/rgb": np.full((720, 1280, 3), 200, dtype=np.uint8)})

    frame = ObservationAdapter(cameras, ()).transform(raw).images["head_camera"]

    assert frame.shape == (480, 640, 3)  # numpy (height, width, channels)
    assert frame.dtype == np.uint8
    assert not frame[:60].any() and not frame[420:].any()  # black bars, not stretched content
    np.testing.assert_array_equal(frame[60:420], np.full((360, 640, 3), 200, dtype=np.uint8))


def test_camera_resize_does_not_pad_a_matching_aspect() -> None:
    """A source of the contract's aspect ratio is scaled only - padding it would shrink the content."""
    cameras = (_camera(shape=[480, 640, 3], resize=True),)
    raw = RawObservation(images={"/head/rgb": np.full((720, 960, 3), 200, dtype=np.uint8)})

    frame = ObservationAdapter(cameras, ()).transform(raw).images["head_camera"]

    assert frame.shape == (480, 640, 3)
    np.testing.assert_array_equal(frame, np.full((480, 640, 3), 200, dtype=np.uint8))


def test_camera_resize_noop_when_already_target_size() -> None:
    """A frame already at the contract's shape passes through untouched (no resize cost)."""
    cameras = (_camera(shape=[480, 640, 3], resize=True),)
    raw = RawObservation(images={"/head/rgb": np.zeros((480, 640, 3), dtype=np.uint8)})

    obs = ObservationAdapter(cameras, ()).transform(raw)

    assert obs.images["head_camera"].shape == (480, 640, 3)


def test_camera_without_resize_rejects_a_differing_resolution() -> None:
    """``resize: false`` rejects an off-shape frame, as dataset-builder does, instead of forwarding it."""
    cameras = (_camera(shape=[480, 640, 3], resize=False),)
    raw = RawObservation(images={"/head/rgb": np.zeros((720, 1280, 3), dtype=np.uint8)})

    with pytest.raises(ValueError, match=r"1280x720.*resize disabled"):
        ObservationAdapter(cameras, ()).transform(raw)


def test_position_velocity_and_wrench_share_or_split_topics() -> None:
    """Two segments can read different fields of one JointState topic (the 56-dim GR00T state)."""
    state = (
        _state(policy_key="left_arm_position", field="position", element_names=FR3_JOINTS),
        _state(policy_key="left_arm_velocity", field="velocity", element_names=FR3_JOINTS),
        _state(
            policy_key="left_wrench",
            topic="/left/wrench",
            message_type="geometry_msgs/WrenchStamped",
        ),
    )
    raw = RawObservation(
        state={
            ("/left/js", "position"): np.arange(7, dtype=np.float32),
            ("/left/js", "velocity"): np.arange(7, 14, dtype=np.float32),
            ("/left/wrench", "wrench"): np.arange(6, dtype=np.float32),
        },
    )

    obs = ObservationAdapter((), state).transform(raw)

    np.testing.assert_allclose(obs.state["left_arm_position"], np.arange(7))
    np.testing.assert_allclose(obs.state["left_arm_velocity"], np.arange(7, 14))
    np.testing.assert_allclose(obs.state["left_wrench"], np.arange(6))


def test_missing_source_topic_raises() -> None:
    """A dropped camera/state stream must fail fast, not silently omit a key."""
    raw = RawObservation(state={("/left/js", "position"): np.zeros(7, dtype=np.float32)})
    with pytest.raises(KeyError):
        ObservationAdapter(_CAMERAS, _STATE).transform(raw)


@pytest.mark.parametrize("published_width", [5, 9])
def test_state_vector_width_mismatch_raises(published_width: int) -> None:
    """A source vector off the contract's width must fail, not pad or truncate silently."""
    raw = RawObservation(
        state={
            ("/left/js", "position"): np.zeros(published_width, dtype=np.float32),  # contract says 7
            ("/left/grip", "position"): np.array([0.42], dtype=np.float32),
        },
        images={"/head/rgb": np.zeros((480, 640, 3), dtype=np.uint8)},
    )
    with pytest.raises(ValueError, match="expected 7"):
        ObservationAdapter(_CAMERAS, _STATE).transform(raw)


_WRENCH_TOPIC = "/left/wrench"
# the node caches the whole message: force xyz then torque xyz
_FULL_WRENCH = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)


def _wrench(element_names: list[str] | None = None) -> PolicySegment:
    overrides = {} if element_names is None else {"element_names": element_names}
    return _state(
        policy_key="left_wrench", topic=_WRENCH_TOPIC, message_type="geometry_msgs/WrenchStamped", **overrides
    )


@pytest.mark.parametrize(
    ("element_names", "expected"),
    [
        (None, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        (["force.x", "force.y", "force.z"], [1.0, 2.0, 3.0]),
        (["torque.z", "force.x"], [6.0, 1.0]),
        (["torque.x", "torque.y", "torque.z", "force.x", "force.y", "force.z"], [4.0, 5.0, 6.0, 1.0, 2.0, 3.0]),
    ],
)
def test_wrench_segment_reads_the_declared_elements_in_declared_order(
    element_names: list[str] | None, expected: list[float]
) -> None:
    """A subset or reordering must match what dataset-builder recorded, not the message's own layout."""
    raw = RawObservation(state={(_WRENCH_TOPIC, "wrench"): _FULL_WRENCH})

    obs = ObservationAdapter((), (_wrench(element_names),)).transform(raw)

    np.testing.assert_array_equal(obs.state["left_wrench"], expected)


def test_wrench_segment_rejects_a_payload_that_is_not_the_full_message_layout() -> None:
    raw = RawObservation(state={(_WRENCH_TOPIC, "wrench"): _FULL_WRENCH[:3]})

    with pytest.raises(ValueError, match="expected 6"):
        ObservationAdapter((), (_wrench(["force.x", "force.y", "force.z"]),)).transform(raw)

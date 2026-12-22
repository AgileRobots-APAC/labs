"""JointState field reordering, which must decode state exactly as the training extractor does.

The node that calls these needs a live ROS runtime, so the per-field orders and snapshot walk are pinned here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pipeline_configs.policy_contract import PolicySegment

from ros2.joint_state_decode import (
    element_orders_by_field,
    reorder_by_names,
    reorder_snapshot,
)

# A duo publishes each arm under its own namespace; the configured order carries the namespace too.
_NAMES = ["left_fr3_joint1", "left_fr3_joint2", "right_fr3_joint1", "right_fr3_joint2"]


def _segment(**overrides: Any) -> PolicySegment:
    defaults = {
        "policy_key": "left_arm",
        "topic": "/left/js",
        "message_type": "sensor_msgs/JointState",
    }
    return PolicySegment.model_validate(defaults | overrides)


def test_reorders_to_configured_joint_order() -> None:
    """A publisher whose array order differs from the trained order is realigned by name."""
    msg_names = [
        "right_fr3_joint2",
        "left_fr3_joint1",
        "right_fr3_joint1",
        "left_fr3_joint2",
    ]
    values = [40.0, 10.0, 30.0, 20.0]
    out = reorder_by_names(msg_names, values, _NAMES)
    np.testing.assert_allclose(out, [10.0, 20.0, 30.0, 40.0])


def test_matches_after_an_underscore_delimited_prefix() -> None:
    """A duo's broadcaster namespaces the contract's bare names, as the training extractor accepts."""
    out = reorder_by_names(["left_fr3_joint2", "left_fr3_joint1"], [2.0, 1.0], ["joint1", "joint2"])
    np.testing.assert_allclose(out, [1.0, 2.0])


@pytest.mark.parametrize("published", ["joint10", "robot/joint1_link"])
def test_rejects_a_name_training_would_not_match(published: str) -> None:
    """Containing the element name is not enough: training would reject this message."""
    with pytest.raises(ValueError, match="missing joint1"):
        reorder_by_names([published], [1.0], ["joint1"])


def test_rejects_values_that_do_not_pair_with_the_names() -> None:
    """A JointState omitting a field (e.g. empty velocity) fails rather than feeding the raw array."""
    with pytest.raises(ValueError, match="4 names but 0 values"):
        reorder_by_names(_NAMES, [], _NAMES)


def test_missing_joint_name_fails_loud() -> None:
    """A configured joint absent from the message fails rather than silently shifting the vector."""
    with pytest.raises(ValueError, match="missing right_fr3_joint1, right_fr3_joint2"):
        reorder_by_names(["left_fr3_joint1", "left_fr3_joint2"], [1.0, 2.0], _NAMES)


def test_ambiguous_name_fails_loud() -> None:
    """A bare name published under both namespaces is ambiguous on a duo and must raise."""
    msg_names = ["left_fr3_joint1", "right_fr3_joint1"]
    with pytest.raises(ValueError, match="ambiguous fr3_joint1"):
        reorder_by_names(msg_names, [1.0, 2.0], ["fr3_joint1"])


def test_orders_are_per_field_not_per_topic() -> None:
    """One topic's position and velocity may be ordered independently: the key carries the field."""
    orders = element_orders_by_field(
        (
            _segment(policy_key="arm_position", field="position", element_names=_NAMES),
            _segment(
                policy_key="arm_velocity",
                field="velocity",
                element_names=list(reversed(_NAMES)),
            ),
        )
    )
    assert orders[("/left/js", "position")] == tuple(_NAMES)
    assert orders[("/left/js", "velocity")] == tuple(reversed(_NAMES))


def test_fixed_layout_segments_carry_no_order() -> None:
    """A wrench resolves by attribute path, so it has no name list to reorder against."""
    segment = _segment(
        policy_key="wrench",
        topic="/left/wrench",
        message_type="geometry_msgs/WrenchStamped",
    )
    assert element_orders_by_field((segment,)) == {}


def test_conflicting_orders_on_one_field_fail_loud() -> None:
    """Two segments reading one topic and field under different orders cannot both be served."""
    segments = (
        _segment(policy_key="arm_a", field="position", element_names=_NAMES),
        _segment(policy_key="arm_b", field="position", element_names=list(reversed(_NAMES))),
    )
    with pytest.raises(ValueError, match="conflicting element_names"):
        element_orders_by_field(segments)


def test_snapshot_reorders_only_the_active_segments() -> None:
    """A subscribed topic no loaded policy reads is left out, so the union costs nothing here."""
    joint_values = {
        ("/left/js", "position"): np.array([40.0, 10.0, 30.0, 20.0], dtype=np.float32),
        ("/left/js", "velocity"): np.array([4.0, 1.0, 3.0, 2.0], dtype=np.float32),
        ("/unread/js", "position"): np.zeros(4, dtype=np.float32),
    }
    joint_names = {
        "/left/js": [
            "right_fr3_joint2",
            "left_fr3_joint1",
            "right_fr3_joint1",
            "left_fr3_joint2",
        ],
        "/unread/js": _NAMES,
    }

    state = reorder_snapshot(joint_values, joint_names, {("/left/js", "position"): _NAMES})

    assert set(state) == {("/left/js", "position")}
    np.testing.assert_allclose(state[("/left/js", "position")], [10.0, 20.0, 30.0, 40.0])


def test_snapshot_omits_topics_that_never_published() -> None:
    """A silent topic yields no entry, leaving the adapter to report the missing segment."""
    assert reorder_snapshot({}, {}, {("/left/js", "position"): _NAMES}) == {}


def test_snapshot_failure_names_the_topic_and_field() -> None:
    """The adapter downstream would only see a width mismatch, so the cause is reported here."""
    joint_values = {("/left/js", "velocity"): np.zeros(0, dtype=np.float32)}

    with pytest.raises(ValueError, match="/left/js velocity: 4 names but 0 values"):
        reorder_snapshot(joint_values, {"/left/js": _NAMES}, {("/left/js", "velocity"): _NAMES})

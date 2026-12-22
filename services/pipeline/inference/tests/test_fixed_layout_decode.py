"""The node caches a fixed-layout message whole; the observation adapter picks each contract's elements from it."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from pipeline_configs.policy_contract import PolicySegment

from adapters.observation_adapter import ObservationAdapter, RawObservation
from ros2.fixed_layout_decode import message_layout_reader


def _segment(message_type: str, element_names: list[str] | None = None) -> PolicySegment:
    overrides = {} if element_names is None else {"element_names": element_names}
    return PolicySegment.model_validate({"policy_key": "k", "topic": "/t", "message_type": message_type} | overrides)


def test_a_wrench_is_cached_in_the_layout_the_adapter_selects_from() -> None:
    segment = _segment("geometry_msgs/WrenchStamped", ["torque.z", "force.x"])
    msg = SimpleNamespace(
        wrench=SimpleNamespace(force=SimpleNamespace(x=1.0, y=2.0, z=3.0), torque=SimpleNamespace(x=4.0, y=5.0, z=6.0))
    )

    cached = message_layout_reader(segment.segment_type)(msg)
    raw = RawObservation(state={(segment.topic, segment.field_name): cached})

    obs = ObservationAdapter((), (segment,)).transform(raw)

    np.testing.assert_array_equal(obs.state["k"], [6.0, 1.0])


def test_a_float32_is_cached_as_a_one_element_float32_vector() -> None:
    cached = message_layout_reader(_segment("std_msgs/Float32").segment_type)(SimpleNamespace(data=0.5))

    assert cached.dtype == np.float32
    np.testing.assert_array_equal(cached, [0.5])

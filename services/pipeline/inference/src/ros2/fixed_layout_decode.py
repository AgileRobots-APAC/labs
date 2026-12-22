"""Decoding of fixed-layout ROS messages independent of ``rclpy``."""

from __future__ import annotations

from collections.abc import Callable
from operator import attrgetter
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pipeline_configs.policy_contract import SegmentType


def message_layout_reader(segment_type: SegmentType) -> Callable[[Any], NDArray[np.float32]]:
    """Read every element of a message in ``segment_type.elements`` order, which the observation adapter indexes."""
    getters = tuple(attrgetter(segment_type.element_path(name)) for name in segment_type.elements)

    def read(msg: Any) -> NDArray[np.float32]:  # noqa: ANN401 - the message type is the segment type's
        return np.fromiter((get(msg) for get in getters), dtype=np.float32, count=len(getters))

    return read

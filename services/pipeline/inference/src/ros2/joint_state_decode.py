"""Pure helpers for decoding ``sensor_msgs/JointState`` fields independent of ``rclpy``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pipeline_configs import PolicySegment, resolve_element_indices


def reorder_by_names(
    msg_names: Sequence[str],
    values: Sequence[float] | NDArray[Any],
    element_names: Sequence[str],
) -> NDArray[Any]:
    """Return ``values`` reordered to ``element_names`` order, resolved as the training extractor does.

    Raises:
        ValueError: If ``values`` does not pair with ``msg_names``, or an element is absent from, or
            ambiguous in, them.
    """
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[0] != len(msg_names):
        raise ValueError(f"{len(msg_names)} names but {arr.shape[0]} values")
    return arr[resolve_element_indices(element_names, msg_names)]


def element_orders_by_field(
    segments: Sequence[PolicySegment],
) -> dict[tuple[str, str], tuple[str, ...]]:
    """Map each name-resolved segment's ``(topic, field)`` to the element order it reads.

    Keyed by field rather than topic so one contract can order a topic's position and velocity
    independently.

    Raises:
        ValueError: If two segments read one topic and field under different element names.
    """
    orders: dict[tuple[str, str], tuple[str, ...]] = {}
    for segment in segments:
        if not segment.resolves_by_name:
            continue
        key = (segment.topic, segment.field_name)
        existing = orders.setdefault(key, segment.element_names)
        if existing != segment.element_names:
            raise ValueError(f"{key} declared with conflicting element_names {existing} and {segment.element_names}")
    return orders


def reorder_snapshot(
    joint_values: Mapping[tuple[str, str], NDArray[Any]],
    joint_names: Mapping[str, Sequence[str]],
    element_orders: Mapping[tuple[str, str], Sequence[str]],
) -> dict[tuple[str, str], NDArray[Any]]:
    """Reorder the JointState arrays ``element_orders`` names, omitting the ones never published.

    Only the active policy's segments are walked, so a subscription no loaded policy reads costs
    nothing past its callback. An omitted entry is reported by the observation adapter as a missing
    segment.

    Raises:
        ValueError: If a field's values cannot be reordered, naming its topic and field.
    """
    snapshot: dict[tuple[str, str], NDArray[Any]] = {}
    for (topic, field_name), element_names in element_orders.items():
        values = joint_values.get((topic, field_name))
        if values is None:
            continue
        try:
            snapshot[(topic, field_name)] = reorder_by_names(joint_names.get(topic, ()), values, element_names)
        except ValueError as exc:
            raise ValueError(f"{topic} {field_name}: {exc}") from exc
    return snapshot

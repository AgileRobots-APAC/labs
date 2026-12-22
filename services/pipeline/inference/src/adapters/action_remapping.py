"""Action remapping — policy action keys -> follower topic commands.

Inference-specific remapping that produces neutral ``Command`` records; the ROS 2 node converts each
to the right message type and publishes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pipeline_configs.policy_contract import PolicySegment
from pipeline_configs.ros_messages import ROSMessageType

from models.observation import Action


@dataclass
class Command:
    """A neutral, publish-ready command for one follower topic."""

    topic: str
    message_type: ROSMessageType
    values: NDArray[Any]


class ActionRemapping:
    """Maps a single ``Action`` onto follower-topic commands via one policy's contract."""

    def __init__(self, outputs: tuple[PolicySegment, ...]) -> None:
        """Store the active contract's action segments."""
        self._outputs = outputs

    def transform(self, action: Action) -> list[Command]:
        """Return one ``Command`` per configured output.

        Raises:
            KeyError: If a configured action key is absent from the action.
            ValueError: If a produced action's width differs from its configured width.
        """
        commands: list[Command] = []
        for segment in self._outputs:
            if segment.policy_key not in action.values:
                raise KeyError(f"action key {segment.policy_key!r} not produced by policy")
            values = np.asarray(action.values[segment.policy_key], dtype=np.float32)
            # Wrong-width commands go straight to hardware; catch model/config drift before publishing.
            if values.shape[0] != segment.width:
                raise ValueError(
                    f"action key {segment.policy_key!r} produced {values.shape[0]} elements, expected {segment.width}"
                )
            commands.append(
                Command(
                    topic=segment.topic,
                    message_type=segment.message_type,
                    values=values,
                )
            )
        return commands

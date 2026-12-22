"""Observation adapter — station topics -> policy-side ``Observation``.

The engine's ROS 2 node does all I/O and hands this adapter a decoded snapshot
(joint-position vectors + RGB frames keyed by *topic*). The adapter reshapes that
into the model's named arrays using the active policy's contract segments, so the
emitted keys are already the model's own names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pipeline_configs import PAD_VALUE, compute_letterbox_geometry
from pipeline_configs.policy_contract import CameraSegment, PolicySegment

from models.observation import Observation


@dataclass
class RawObservation:
    """Decoded latest values; state keyed by ``(topic, field_name)``, images by absolute topic."""

    state: dict[tuple[str, str], NDArray[Any]] = field(default_factory=dict)
    images: dict[str, NDArray[Any]] = field(default_factory=dict)
    instruction: str = ""


class ObservationAdapter:
    """Maps a ``RawObservation`` onto the model's named arrays via one policy's contract."""

    def __init__(self, cameras: tuple[CameraSegment, ...], state: tuple[PolicySegment, ...]) -> None:
        """Store the active contract's camera and state segments."""
        self._cameras = cameras
        self._state = state

    def transform(self, raw: RawObservation) -> Observation:
        """Build the neutral ``Observation`` the policy client consumes.

        Raises:
            KeyError: If a configured mapping's topic is missing from the snapshot.
            ValueError: If a topic's payload width, or a camera's frame geometry, differs from the contract's.
        """
        state_dict: dict[str, NDArray[Any]] = {}
        for segment in self._state:
            key = (segment.topic, segment.field_name)
            if key not in raw.state:
                raise KeyError(
                    f"state segment {segment.topic!r} field {segment.field_name!r} not present in observation"
                )
            vec = np.asarray(raw.state[key], dtype=np.float32)
            if not segment.resolves_by_name:
                vec = _declared_elements(segment, vec)
            # Topic payload width must match the model's configured proprio width; fail on drift
            if vec.shape[0] != segment.width:
                raise ValueError(
                    f"state segment {segment.topic!r} field {segment.field_name!r} produced {vec.shape[0]} "
                    f"elements, expected {segment.width}"
                )
            state_dict[segment.policy_key] = vec

        images: dict[str, NDArray[Any]] = {}
        for camera in self._cameras:
            if camera.topic not in raw.images:
                raise KeyError(f"camera source topic {camera.topic!r} not present in observation")
            img = np.asarray(raw.images[camera.topic], dtype=np.uint8)
            images[camera.policy_key] = _fit(img, camera)

        return Observation(state=state_dict, images=images, instruction=raw.instruction)


def _declared_elements(segment: PolicySegment, message_values: NDArray[Any]) -> NDArray[Any]:
    """Pick a fixed-layout segment's declared elements, in declared order, out of its whole message.

    Raises:
        ValueError: If ``message_values`` is not the message type's full layout.
    """
    layout = segment.segment_type.elements
    if message_values.shape[0] != len(layout):
        raise ValueError(
            f"state segment {segment.topic!r} field {segment.field_name!r} produced {message_values.shape[0]} "
            f"elements, expected {len(layout)} ({segment.message_type.value})"
        )
    return message_values[[layout.index(name) for name in segment.element_names]]


def _fit(image: NDArray[Any], camera: CameraSegment) -> NDArray[Any]:
    """Letterbox an RGB frame into the camera's shape; a frame already at that shape passes through.

    Uses pipeline_configs' shared geometry so a policy is served the same framing/padding dataset-builder's
    ffmpeg scale+pad produced it trained on; only the shrink/grow kernel split is duplicated per backend

    Raises:
        ValueError: If the frame differs from the camera's shape and ``resize`` is disabled.
    """
    height, width = image.shape[0], image.shape[1]
    if (height, width) == (camera.height, camera.width):
        return image
    if not camera.resize:
        raise ValueError(
            f"camera {camera.policy_key!r} published {width}x{height} but the contract declares "
            f"{camera.width}x{camera.height} with resize disabled"
        )
    import cv2  # lazy import, mirroring pipeline_wire  # noqa: PLC0415

    geometry = compute_letterbox_geometry((height, width), (camera.height, camera.width))
    # INTER_AREA for shrinking, INTER_LINEAR for growing: the kernel split ffmpeg's swscale flags make
    shrinking = geometry.width * geometry.height < width * height
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    scaled = cv2.resize(image, (geometry.width, geometry.height), interpolation=interpolation)
    if not geometry.is_padded:
        return scaled
    padded = cv2.copyMakeBorder(
        scaled,
        geometry.top,
        geometry.bottom,
        geometry.left,
        geometry.right,
        cv2.BORDER_CONSTANT,
        value=[PAD_VALUE] * camera.channels,
    )
    return np.asarray(padded, dtype=np.uint8)

"""Engine-owned ROS 2 node: the single I/O point for observations and actions.

Subscribes to the sensor/state/instruction/pause topics and publishes remapped actions to the
follower topics the controller-coordinator follows — the same role as data-collection's
``robot.py``. Spins in a background thread so callbacks arrive continuously. Also owns the
``CoordinatorClient`` handshake.

Subscriptions and publishers are static ROS wiring covering the *union* of every known policy
contract's topics: rewiring per load would put DDS discovery on each hot-swap's critical path and
would need rollback whenever a load aborts with the previous policy still live
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import rclpy  # type: ignore
import rclpy.executors  # type: ignore
import rclpy.node  # type: ignore
import rclpy.qos  # type: ignore
from cv_bridge import CvBridge  # type: ignore
from geometry_msgs.msg import WrenchStamped  # type: ignore
from loguru import logger
from numpy.typing import NDArray
from pipeline_configs.policy_contract import PolicyContract, PolicySegment
from pipeline_configs.ros_messages import ROSMessageType
from pipeline_configs.station import StationConfig
from sensor_msgs.msg import Image, JointState  # type: ignore
from std_msgs.msg import Bool, Float32, String  # type: ignore

from adapters.action_remapping import Command
from adapters.observation_adapter import RawObservation
from configs.inference import InferenceConfig
from ros2.callback_isolation import isolated
from ros2.coordinator_client import CoordinatorClient
from ros2.fixed_layout_decode import message_layout_reader
from ros2.joint_state_decode import reorder_snapshot
from services.readiness import PolicyReadiness, topic_readiness

# ROS message types the node can publish as an action; anything else has no publish path
_PUBLISHABLE: dict[ROSMessageType, type] = {
    ROSMessageType.JOINT_STATE: JointState,
    ROSMessageType.FLOAT32: Float32,
}
# ROS message types a state segment can subscribe to
_STATE_SUBSCRIBABLE: dict[ROSMessageType, type] = {
    ROSMessageType.JOINT_STATE: JointState,
    ROSMessageType.WRENCH_STAMPED: WrenchStamped,
    ROSMessageType.FLOAT32: Float32,
}


class EngineNode:
    """The engine's robot I/O, backed by a single ``rclpy`` node."""

    def __init__(
        self,
        config: InferenceConfig,
        station_config: StationConfig,
        contracts: Mapping[str, PolicyContract],
    ) -> None:
        """Create the node, subscriptions, publishers, and coordinator client."""
        self._config = config
        self._bridge = CvBridge()
        self._lock = threading.Lock()

        # Writers rebind the entries below wholesale rather than mutating them, so what read_raw
        # snapshots under the lock stays valid once it releases it.
        # JointState arrays as published, with the name list they are parallel to
        self._joint_values: dict[tuple[str, str], NDArray[Any]] = {}
        self._joint_names: dict[str, tuple[str, ...]] = {}
        # Fixed-layout state (wrench, float32): no name list, so nothing to reorder
        self._fixed_values: dict[tuple[str, str], NDArray[Any]] = {}
        # Element order of the active policy only, keyed by (topic, field_name)
        self._element_orders: dict[tuple[str, str], tuple[str, ...]] = {}
        self._images: dict[str, NDArray[Any]] = {}
        # Receive time, not header stamp: Float32 has none and sensor clocks aren't assumed synced
        self._last_arrival: dict[str, float] = {}
        self._last_publish: float | None = None
        self._instruction: str = config.extra_topics.default_instruction
        # registered by InferenceEngine after node creation
        self._pause_callback: Callable[[bool], None] | None = None
        self._coordinator_state_callback: Callable[[str, str], None] | None = None

        self._node = rclpy.create_node("inference_engine_node")
        self._publishers: dict[str, Any] = {}
        self._setup_io(tuple(contracts.values()))

        self.coordinator = CoordinatorClient(self._node, station_config)
        self.coordinator.register_state_callback(self._on_coordinator_state)

        self._executor = rclpy.executors.SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._spin_thread = threading.Thread(target=self._executor.spin, daemon=True, name="inference_spin")
        self._spin_thread.start()
        logger.info("Inference ROS 2 node spinning")

    @staticmethod
    def _segments_by_topic(label: str, segments: Iterable[PolicySegment]) -> dict[str, PolicySegment]:
        """Map each topic to one representative segment, as one subscription or publisher serves them all.

        Segments sharing a topic (different fields of one JointState, or two policy families reading
        the same stream) must agree on the message type; their ``policy_key`` is each contract's own.
        """
        by_topic: dict[str, PolicySegment] = {}
        for segment in segments:
            existing = by_topic.setdefault(segment.topic, segment)
            if existing.message_type is not segment.message_type:
                raise ValueError(
                    f"{label} topic {segment.topic!r} declared with conflicting message types "
                    f"{existing.message_type.value!r} and {segment.message_type.value!r}"
                )
        return by_topic

    def _setup_io(self, contracts: Sequence[PolicyContract]) -> None:
        # Matches franka_robot_state_broadcaster's SensorDataQoS (BEST_EFFORT)
        state_qos = rclpy.qos.qos_profile_sensor_data
        # One subscription per unique topic; each callback decodes every field it can, so multiple
        # segments reading different fields of the same message share it
        state_topics = self._segments_by_topic("state", (s for contract in contracts for s in contract.state))
        for topic, segment in state_topics.items():
            msg_cls = _STATE_SUBSCRIBABLE.get(segment.message_type)
            if msg_cls is None:
                raise ValueError(f"state topic {topic!r} has no decoder for {segment.message_type.value!r}")
            if segment.message_type is ROSMessageType.JOINT_STATE:
                callback = partial(self._on_joint_state, topic)
            else:
                read = message_layout_reader(segment.segment_type)
                callback = partial(self._on_fixed_layout, topic, segment.field_name, read)
            self._node.create_subscription(msg_cls, topic, isolated(topic, callback), state_qos)

        for topic in {camera.topic for contract in contracts for camera in contract.cameras}:
            self._node.create_subscription(Image, topic, isolated(topic, partial(self._on_image, topic)), 10)

        instruction_topic = self._config.extra_topics.instruction_topic
        self._node.create_subscription(String, instruction_topic, isolated(instruction_topic, self._on_instruction), 10)
        pause_topic = self._config.extra_topics.pause_topic
        self._node.create_subscription(Bool, pause_topic, isolated(pause_topic, self._on_pause), 10)

        action_topics = self._segments_by_topic("action", (s for contract in contracts for s in contract.action))
        for topic, segment in action_topics.items():
            msg_cls = _PUBLISHABLE.get(segment.message_type)
            if msg_cls is None:
                supported = ", ".join(sorted(known.value for known in _PUBLISHABLE))
                raise ValueError(
                    f"action topic {topic!r} cannot be published as {segment.message_type.value!r} "
                    f"(supported: {supported})"
                )
            self._publishers[topic] = self._node.create_publisher(msg_cls, topic, 10)

        logger.info(
            f"Subscribed to the union of {len(contracts)} policy contracts: "
            f"{len(state_topics)} state topics, {len(self._publishers)} action topics"
        )

    # ----- subscription callbacks -----
    def _on_joint_state(self, topic: str, msg: JointState) -> None:
        # Stored as published: name-based reordering is O(joints x names) pure Python, so it runs at
        # the control rate in read_raw instead of at the broadcaster's rate here
        with self._lock:
            self._joint_names[topic] = tuple(msg.name)
            self._joint_values[(topic, "position")] = np.asarray(msg.position, dtype=np.float32)
            self._joint_values[(topic, "velocity")] = np.asarray(msg.velocity, dtype=np.float32)
            self._joint_values[(topic, "effort")] = np.asarray(msg.effort, dtype=np.float32)
            self._last_arrival[topic] = time.monotonic()

    def _on_fixed_layout(
        self,
        topic: str,
        field_name: str,
        read: Callable[[Any], NDArray[np.float32]],
        msg: Any,  # noqa: ANN401 - the message type is the segment type's
    ) -> None:
        values = read(msg)
        with self._lock:
            self._fixed_values[(topic, field_name)] = values
            self._last_arrival[topic] = time.monotonic()

    def _on_image(self, topic: str, msg: Image) -> None:
        image = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        with self._lock:
            self._images[topic] = np.asarray(image, dtype=np.uint8)
            self._last_arrival[topic] = time.monotonic()

    def _on_instruction(self, msg: String) -> None:
        with self._lock:
            self._instruction = msg.data
        logger.info(f"Instruction updated: {msg.data!r}")

    def _on_pause(self, msg: Bool) -> None:
        if self._pause_callback is not None:
            self._pause_callback(bool(msg.data))

    def _on_coordinator_state(self, namespace: str, state: str) -> None:
        """Notify the engine, then propagate an autonomous fault to peer coordinators.

        The engine callback runs first to stop publication promptly, but callbacks are asynchronous
        and may lag behind a fault. The control loop therefore checks coordinator state immediately
        before publishing. Recovery is propagated here because coordinator commands are station-wide.
        """
        if self._coordinator_state_callback is not None:
            try:
                self._coordinator_state_callback(namespace, state)
            except Exception:
                logger.exception(f"Engine coordinator-state handler failed for {namespace!r} -> {state}")
        if state != "AUTORECOVERY":
            return
        logger.warning(f"Controller coordinator {namespace!r} entered AUTORECOVERY; propagating to peers")
        try:
            self.coordinator.start_autorecovery()
        except Exception:
            logger.exception("Failed to propagate start_autorecovery to peer coordinator(s)")

    def set_pause_callback(self, cb: Callable[[bool], None]) -> None:
        """Register the engine's pause/resume handler for the ``/inference/pause`` topic."""
        self._pause_callback = cb

    def set_coordinator_state_callback(self, cb: Callable[[str, str], None]) -> None:
        """Register the engine's handler for coordinator state changes."""
        self._coordinator_state_callback = cb

    def set_instruction(self, instruction: str) -> None:
        """Set the live instruction from the HTTP control plane."""
        with self._lock:
            self._instruction = instruction
        logger.info(f"Instruction updated: {instruction!r}")

    def get_instruction(self) -> str:
        """Return the live instruction, whichever plane last set it."""
        with self._lock:
            return self._instruction

    def set_element_orders(self, orders: Mapping[tuple[str, str], tuple[str, ...]]) -> None:
        """Set the order ``read_raw`` reorders to; pre-validated by the caller so this cannot fail."""
        with self._lock:
            self._element_orders = dict(orders)

    def validate_element_orders(self, orders: Mapping[tuple[str, str], tuple[str, ...]]) -> None:
        """Raise whatever a control step would for ``orders``, so a bad order fails the load instead.

        Raises:
            ValueError: If a named element is absent from, or ambiguous in, the published names.
        """
        with self._lock:
            joint_values, joint_names = (
                dict(self._joint_values),
                dict(self._joint_names),
            )
        reorder_snapshot(joint_values, joint_names, orders)

    # ----- backend interface -----
    def read_raw(self) -> RawObservation:
        """Return a snapshot of the latest values, reordered to the active policy's element order."""
        with self._lock:
            # Values and names copied in one acquisition, so a reorder can never pair a new message's
            # names with an older message's array
            joint_values, joint_names = (
                dict(self._joint_values),
                dict(self._joint_names),
            )
            orders, state = self._element_orders, dict(self._fixed_values)
            images, instruction = dict(self._images), self._instruction
        # Reordering stays outside the lock so it cannot stall the subscription callbacks
        state.update(reorder_snapshot(joint_values, joint_names, orders))
        return RawObservation(state=state, images=images, instruction=instruction)

    def publish(self, commands: list[Command]) -> None:
        """Publish remapped commands to their follower topics."""
        for cmd in commands:
            publisher = self._publishers.get(cmd.topic)
            if publisher is None:
                logger.warning(f"No publisher for command topic {cmd.topic!r}")
                continue
            if cmd.message_type is ROSMessageType.JOINT_STATE:
                msg = JointState()
                msg.header.stamp = self._node.get_clock().now().to_msg()
                msg.position = [float(v) for v in cmd.values.ravel()]
                publisher.publish(msg)
            else:  # Float32; _setup_io rejected anything else at wiring time
                publisher.publish(Float32(data=float(cmd.values.ravel()[0])))
        self._last_publish = time.monotonic()

    def publish_gap_s(self) -> float | None:
        """Return the seconds since the last command publish, or ``None`` before the first one."""
        last_publish = self._last_publish
        return None if last_publish is None else time.monotonic() - last_publish

    def safe_hold(self) -> None:
        """Stop commanding motion.

        NOTE: the prototype stops publishing and lets the controller hold the last
        commanded pose; an explicit hold command is deferred.
        """
        logger.info("safe_hold: inference stopped publishing follower commands")

    # The caller passes the topics one policy needs, a subset of the union this node subscribes to
    def input_readiness(self, topics: Sequence[str], max_age_s: float) -> PolicyReadiness:
        """Return which of ``topics`` are missing or older than ``max_age_s``."""
        with self._lock:
            return topic_readiness(self._last_arrival, topics, max_age_s, time.monotonic())

    def cleanup(self) -> None:
        """Tear down the executor and node."""
        with contextlib.suppress(Exception):
            self.coordinator.cleanup()
        with contextlib.suppress(Exception):
            self._executor.shutdown(timeout_sec=1.0)
        with contextlib.suppress(Exception):
            self._spin_thread.join(timeout=1.0)
        with contextlib.suppress(Exception):
            self._node.destroy_node()

"""Controller-coordinator handshake client.

NOTE: Copy-pasted (and lightly adapted) from data-collection's
``services/franka_robot.py`` per the prototype decision to defer extracting a
shared ``coordinator-client`` package. Keep changes here minimal so the eventual
extraction is a straight move.

There is no owner/lease on the coordinator yet: the operator guarantees no other
node commands the arm while inference runs.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import rclpy  # type: ignore
import rclpy.client  # type: ignore
import rclpy.node  # type: ignore
import rclpy.qos  # type: ignore
import rclpy.subscription  # type: ignore
from loguru import logger
from pipeline_configs.station import StationConfig
from std_msgs.msg import String  # type: ignore
from std_srvs.srv import Trigger  # type: ignore


class CoordinatorClient:
    """Drives ``get_ready``/``start_operating``/``stop`` and tracks ``~/state``."""

    def __init__(self, node: rclpy.node.Node, station_config: StationConfig) -> None:
        """Create service clients and state subscribers per Franka coordinator."""
        self._node = node
        self._clients: dict[str, dict[str, rclpy.client.Client]] = {}
        self._state_subs: dict[str, rclpy.subscription.Subscription] = {}
        self.states: dict[str, str] = {}
        self._state_callbacks: list[Callable[[str, str], None]] = []
        self._state_changed = threading.Condition()
        self._state_callback_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cc_state_cb")
        self._init_coordinators(station_config)

    def _init_coordinators(self, station_config: StationConfig) -> None:
        for teleop_robot in station_config.embodiment.teleop_robots or []:
            if teleop_robot.config.follower_device != "franka_fr3":
                continue
            namespace = teleop_robot.config.namespace or ""
            prefix = f"/{namespace}" if namespace else ""
            self._clients[namespace] = {
                "get_ready": self._node.create_client(Trigger, f"{prefix}/controller_coordinator/get_ready"),
                "start_operating": self._node.create_client(
                    Trigger, f"{prefix}/controller_coordinator/start_operating"
                ),
                "stop": self._node.create_client(Trigger, f"{prefix}/controller_coordinator/stop"),
                "start_autorecovery": self._node.create_client(
                    Trigger, f"{prefix}/controller_coordinator/start_autorecovery"
                ),
            }
            self.states[namespace] = "UNKNOWN"
            qos = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
            self._state_subs[namespace] = self._node.create_subscription(
                String,
                f"{prefix}/controller_coordinator/state",
                lambda msg, ns=namespace: self._on_state(ns, msg),
                qos,
            )

    def _on_state(self, namespace: str, msg: String) -> None:
        if self.states.get(namespace) == msg.data:
            return
        logger.info(f"Controller coordinator {namespace!r} state -> {msg.data}")
        new_state = msg.data
        self.states[namespace] = new_state
        with self._state_changed:
            self._state_changed.notify_all()
        callbacks = list(self._state_callbacks)

        def _invoke() -> None:
            for cb in callbacks:
                try:
                    cb(namespace, new_state)
                except Exception:
                    logger.exception(f"Coordinator state callback failed for {namespace!r}")

        # Dispatch off the ROS spin thread so a slow/blocking callback can't stall other subscriptions.
        self._state_callback_worker.submit(_invoke)

    def _mismatched(self, expected: set[str]) -> dict[str, str]:
        # The coordinator set is fixed after initialization; callbacks only replace existing values
        return {ns: s for ns, s in self.states.items() if s not in expected}

    def _wait_for_states(self, expected: set[str], timeout: float, cancel: threading.Event | None = None) -> None:
        def _done() -> bool:
            return (cancel is not None and cancel.is_set()) or not self._mismatched(expected)

        with self._state_changed:
            reached = self._state_changed.wait_for(_done, timeout=timeout)
        if cancel is not None and cancel.is_set():
            raise RuntimeError(f"Wait for {expected!r} cancelled: {self._mismatched(expected)}")
        if reached:
            return
        raise RuntimeError(f"Coordinator(s) did not reach {expected!r} within {timeout}s: {self._mismatched(expected)}")

    def _trigger(self, action: str, timeout_s: float = 7.0) -> None:  # noqa: C901
        available: list[rclpy.client.Client] = []
        unavailable: list[str] = []
        for clients in self._clients.values():
            client = clients[action]
            if client.wait_for_service(timeout_sec=5.0):
                available.append(client)
            else:
                unavailable.append(client.srv_name)
        if unavailable:
            raise RuntimeError(f"Controller coordinator service(s) not available: {unavailable}")

        done_event = threading.Event()
        pending = [len(available)]

        def _on_done(_f: rclpy.Future) -> None:
            pending[0] -= 1
            if pending[0] == 0:
                done_event.set()

        futures: list[tuple[str, rclpy.Future]] = []
        for client in available:
            future = client.call_async(Trigger.Request())
            future.add_done_callback(_on_done)
            futures.append((client.srv_name, future))
        done_event.wait(timeout=timeout_s)

        errors: list[str] = []
        for name, future in futures:
            if not future.done():
                errors.append(f"Service call to {name} timed out")
            elif not future.result().success:
                errors.append(f"Service {name} returned failure: {future.result().message}")
        if errors:
            raise RuntimeError("; ".join(errors))

    def get_ready(self, timeout: float = 3.0) -> None:
        """Move all coordinators to READY."""
        self._trigger("get_ready")
        self._wait_for_states({"READY"}, timeout)

    def start_operating(self, timeout: float = 3.0) -> None:
        """Move all coordinators to SYNCING/FOLLOWING (start commanding the arm)."""
        self._trigger("start_operating")
        self._wait_for_states({"SYNCING", "FOLLOWING"}, timeout)

    def wait_for_following(self, timeout: float, cancel: threading.Event | None = None) -> None:
        """Block until every coordinator reaches FOLLOWING (the move-to-start / sync-complete signal)."""
        self._wait_for_states({"FOLLOWING"}, timeout, cancel)

    def wake_waiters(self) -> None:
        """Re-check in-progress waits, so a just-set cancel event takes effect without a state change."""
        with self._state_changed:
            self._state_changed.notify_all()

    def wait_until_recovered(self, timeout: float, cancel: threading.Event | None = None) -> None:
        """Block until no coordinator is AUTORECOVERY (it resolves itself to READY, or IDLE on failure)."""
        recovering = {ns: s for ns, s in self.states.items() if s == "AUTORECOVERY"}
        if not recovering:
            return
        logger.info(f"Waiting up to {timeout}s for coordinator(s) to leave AUTORECOVERY: {sorted(recovering)}")

        def _done() -> bool:
            return (cancel is not None and cancel.is_set()) or "AUTORECOVERY" not in self.states.values()

        with self._state_changed:
            recovered = self._state_changed.wait_for(_done, timeout=timeout)
        if cancel is not None and cancel.is_set():
            raise RuntimeError(f"Wait for AUTORECOVERY to end cancelled: {self.state_snapshot()}")
        if recovered:
            return
        raise RuntimeError(f"Coordinator(s) still in AUTORECOVERY after {timeout}s: {self.state_snapshot()}")

    def not_following(self) -> dict[str, str]:
        """Return coordinators that are not FOLLOWING as ``{namespace: state}``."""
        return self._mismatched({"FOLLOWING"})

    def state_snapshot(self) -> dict[str, str]:
        """Return the last known state of every coordinator as ``{namespace: state}``."""
        return dict(self.states)

    def stop(self, timeout: float = 5.0) -> None:
        """Move all coordinators back to IDLE."""
        self._trigger("stop")
        self._wait_for_states({"IDLE"}, timeout)

    def start_autorecovery(self) -> None:
        """Trigger all coordinators to autorecover.

        Fire-and-forget: coordinators reach AUTORECOVERY asynchronously and independently,
        so this doesn't wait for a matching state like ``get_ready``/``start_operating``/``stop`` do.
        """
        self._trigger("start_autorecovery")

    def register_state_callback(self, cb: Callable[[str, str], None]) -> None:
        """Register a coordinator-state-change listener (namespace, state)."""
        self._state_callbacks.append(cb)

    def cleanup(self) -> None:
        """Shut down the state callback worker thread."""
        try:
            self._state_callback_worker.shutdown(wait=False, cancel_futures=True)
        except Exception:
            logger.exception("Failed to shut down controller coordinator state callback worker")

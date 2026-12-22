"""Inference orchestrator: control loop + policy lifecycle + hot reload.

Holds the active policy behind a lock so it can be swapped atomically without restarting the
process. Everything derived from the loaded policy's contract — adapters, action buffer, control
period — is committed in that same locked block and read back as one snapshot per control tick, so
a hot-swap can never mix one policy's adapters with another's.

Deferred safety item: control arbitration/lease.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger
from pipeline_configs import load_policy_contract, policy_contract_filename, policy_interface_digest
from pipeline_configs.policy_contract import PolicyContract
from pipeline_configs.ros_messages import ROSMessageType
from pipeline_configs.station import StationConfig
from statemachine.exceptions import TransitionNotAllowed

from adapters.action_remapping import ActionRemapping, Command
from adapters.observation_adapter import ObservationAdapter
from configs.inference import InferenceConfig
from policies.base import Policy
from policies.checkpoint_manifests import checkpoint_path, published_manifest, refuse_incompatible
from policies.checkpoints import LocalCheckpoint, list_local_checkpoints
from policies.registry import POLICIES, sidecar_transports
from policies.transport import LocalServerTransport
from ros2.joint_state_decode import element_orders_by_field
from services.action_buffer import BlendingActionBuffer
from services.checkpoint_stager import CheckpointStager, StageStatus
from services.checks import check_topics_ready
from state_machine.engine import EngineState, EngineStateMachine

if TYPE_CHECKING:
    from ros2.node import EngineNode

# Tick period while no policy is loaded; only sets how fast the loop notices one arriving
_IDLE_POLL_PERIOD_S = 0.05
# Publishing rate for the reset-to-home and starting command publishers
_SYNC_REPUBLISH_PERIOD_S = 0.05
# Coordinator states in which a follower controller is actively driving the arm
_COMMANDING_COORDINATOR_STATES = frozenset({"SYNCING", "FOLLOWING"})
# Unload already paused, so it waits out an in-flight release (get_ready 3 s + stop 5 s) instead of failing
_UNLOAD_COORDINATOR_WAIT_S = 8.0
# Mirrors max_time_diff in franka_follower_controllers' joint_follower_controller.cpp: the follower
# shuts down on a target arriving this long after the previous one
_FOLLOWER_MAX_TARGET_GAP_S = 0.5
# Headroom for timestamp, delivery and executor delay outside the engine's gap; erring low only costs a resumable pause
_FOLLOWER_GAP_MARGIN_S = 0.05


class EngineConflictError(RuntimeError):
    """Raised when an operation is refused, without side effects, due to a conflicting engine state."""


class ResetInterruptedError(RuntimeError):
    """Raised when a pause ends reset-to-home early; an operator action, not a fault."""


@dataclass(frozen=True)
class _ResetTarget:
    """A teleop follower topic reset-to-home can command, with its publish message type."""

    topic: str
    message_type: ROSMessageType


def _teleop_reset_targets(station_config: StationConfig) -> dict[str, _ResetTarget]:
    """Reset-to-home target per teleop robot, keyed by the station teleop_robot id."""
    return {
        robot.id: _ResetTarget(
            topic=robot.config.resolve_topic(robot.config.follower_topic),
            # use_enum_values stores the value string on the config, so round-trip to the enum
            message_type=ROSMessageType(robot.config.ros_message_type),
        )
        for robot in station_config.embodiment.teleop_robots or []
    }


def _validate_reset_home_keys(home_ids: set[str], device_ids: set[str]) -> None:
    """Reject a home config that does not cover exactly the station's teleop devices."""
    if home_ids != device_ids:
        raise ValueError(
            f"reset.home keys {sorted(home_ids)} must equal the station's teleop robot ids {sorted(device_ids)}"
        )


class InferenceEngine:
    """Owns the policy, the control loop, and the coordinator handshake."""

    def __init__(self, config: InferenceConfig, node: EngineNode, station_config: StationConfig) -> None:
        """Wire the engine to its ROS 2 node; the contract-derived pieces arrive on load_policy."""
        self._config = config
        self._node = node
        self._obs_adapter: ObservationAdapter | None = None
        self._remapper: ActionRemapping | None = None
        self._control_period = _IDLE_POLL_PERIOD_S

        # Dict for building the reset-to-home Commands with the follower topic and message type
        self._reset_targets = _teleop_reset_targets(station_config)
        if config.reset is not None:
            _validate_reset_home_keys(set(config.reset.home), set(self._reset_targets))

        # Real sizing comes from the loaded policy's contract (load_policy). Placeholder until then;
        # pause() calls .clear() unconditionally, so this must never be None.
        self._buffer = BlendingActionBuffer()
        self._transports: dict[str, LocalServerTransport] = sidecar_transports(config.policy)
        self._stager = CheckpointStager(config.checkpoints_mount_dir)
        self._policy: Policy | None = None
        self._active: tuple[str, str] | None = None  # (type, checkpoint)
        self._required_topics: tuple[str, ...] = ()
        # Set only by an automatic pause, so the UI can say why the robot stopped on its own
        self._pause_reason: str | None = None
        # Guards (_policy, _active, _sm) for a consistent (state, policy) snapshot; acquire
        # before firing any SM event (hooks never re-take it, so the order can't deadlock).
        self._lock = threading.RLock()
        self._sm = EngineStateMachine()
        # Separate from _lock: coordinator handshakes run for seconds, far longer than _lock
        self._coordinator_handshake_lock = threading.Lock()
        # Set by pause() so a STARTING/RESETTING sync aborts now instead of finishing the move
        self._hold_cancel = threading.Event()
        # load_policy/unload both mutate the policy across multi-second work outside _lock, so an
        # engine-state check alone cannot keep them from interleaving
        self._policy_lifecycle_lock = threading.Lock()
        self._stop = threading.Event()
        self._loop_thread: threading.Thread | None = None
        self._node.set_pause_callback(self._on_pause_signal)
        self._node.set_coordinator_state_callback(self._on_coordinator_state)

    @property
    def state(self) -> EngineState:
        """Return the current engine state."""
        return self._sm.state

    @property
    def pause_reason(self) -> str | None:
        """Return why the engine last paused itself, until the next start, load, or unload."""
        with self._lock:
            return self._pause_reason

    @property
    def active_policy(self) -> tuple[str, str] | None:
        """Return the active ``(type, checkpoint)`` tuple, if any."""
        return self._active

    @property
    def instruction(self) -> str:
        """Return the live instruction from the ROS or HTTP control plane"""  # noqa: D415
        return self._node.get_instruction()

    def unload_all_sidecars(self) -> None:
        """Clear every sidecar session at startup."""
        types_by_transport: dict[int, list[str]] = {}
        transports: dict[int, LocalServerTransport] = {}
        for policy_type, transport in self._transports.items():
            types_by_transport.setdefault(id(transport), []).append(policy_type)
            transports[id(transport)] = transport
        for key, transport in transports.items():
            types = types_by_transport[key]
            try:
                dropped = transport.unload_all()
            except Exception as e:
                logger.warning(f"UnloadAll failed at startup for sidecar serving {types}: {e}")
                continue
            if dropped:
                logger.warning(f"UnloadAll dropped {dropped} orphaned session(s) at startup for sidecar {types}")

    def stage_checkpoint(self, policy_type: str, ref: str) -> StageStatus:
        """Begin staging a checkpoint ref into ``policy_type``'s subfolder; return pollable status.

        Separate from ``load_policy`` so a multi-GB download never blocks the control plane;
        the READY status carries the relative ref for ``load_policy``.
        """
        self._require_known_policy(policy_type)
        return self._stager.stage(policy_type, ref)

    def checkpoint_status(self, policy_type: str, ref: str) -> StageStatus | None:
        """Return the latest staging status for ``(policy_type, ref)``, or None if never staged."""
        return self._stager.get_status(policy_type, ref)

    def available_checkpoints(self, policy_type: str) -> list[LocalCheckpoint]:
        """List checkpoints already present under ``policy_type``'s staging root."""
        self._require_known_policy(policy_type)
        return list_local_checkpoints(os.path.join(self._config.checkpoints_mount_dir, policy_type))

    @staticmethod
    def _require_known_policy(policy_type: str) -> None:
        if policy_type not in POLICIES:
            raise ValueError(f"Unknown policy type {policy_type!r}; known: {sorted(POLICIES)}")

    def load_policy(
        self,
        policy_type: str,
        checkpoint: str,
        kwargs: dict[str, str] | None = None,
        *,
        allow_contract_mismatch: bool = False,
    ) -> None:
        """Load (or hot-swap) a policy; leaves the engine PAUSED on success.

        ``checkpoint`` must be an already-staged ref relative to ``checkpoints_dir``
        (the READY output of ``stage_checkpoint``). Topic-readiness is checked before
        enabling motion; the sidecar checks shapes against the checkpoint's config.json. Raises
        ``EngineConflictError`` if another load/unload is in progress, and
        ``CheckpointIncompatibleError`` if the checkpoint's manifest names another policy family or,
        unless overridden, another policy interface.
        """
        with self._policy_lifecycle("load"):
            self._load_policy(policy_type, checkpoint, kwargs, allow_contract_mismatch)

    def _load_policy(
        self, policy_type: str, checkpoint: str, kwargs: dict[str, str] | None, allow_contract_mismatch: bool
    ) -> None:
        """Body of ``load_policy``; the caller holds the policy-lifecycle lock."""
        self._require_known_policy(policy_type)
        transport = self._transports.get(policy_type)
        if transport is None:
            raise ValueError(f"No transport configured for policy type {policy_type!r}")

        # The sidecar mounts <checkpoints_dir>/<type>/, so the ref must already be staged
        # there; fail early naming the staging step instead of a deep sidecar load error.
        staging_root = os.path.join(self._config.checkpoints_mount_dir, policy_type)
        if not os.path.exists(checkpoint_path(Path(staging_root), checkpoint)):
            raise FileNotFoundError(
                f"checkpoint {checkpoint!r} is not staged under {staging_root!r}; "
                "POST /inference/checkpoints to stage it first"
            )

        # Load the contract before entering LOADING, in case it fails
        contract = load_policy_contract(policy_contract_filename(policy_type))
        manifest = published_manifest(Path(staging_root), checkpoint)
        if manifest is None:
            # Hub and pre-manifest checkpoints keep loading; nothing downstream consumes their provenance
            logger.warning(f"Loading {checkpoint!r} with provenance unknown: it carries no manifest")
        else:
            refuse_incompatible(
                manifest,
                policy_type,
                policy_interface_digest(contract),
                allow_contract_mismatch=allow_contract_mismatch,
            )
        # Raise early if the width's of the home vectors don't match the contract's action segments
        self._validate_reset_home_widths(contract)
        # Gate on what THIS policy reads, not the union the node subscribes to
        required_topics = contract.input_topics
        element_orders = element_orders_by_field(contract.state)

        with self._lock:
            try:
                self._sm.begin_load()
            except TransitionNotAllowed as e:
                raise EngineConflictError(f"load rejected while {self._sm.state.value}: pause first") from e

        # Slow work runs outside the lock so pause/error stays responsive during a multi-second load.
        policy: Policy | None = None
        try:
            check_topics_ready(
                self._node,
                required_topics,
                self._config.checks.topic_ready_timeout_s,
                self._config.checks.max_obs_age_s,
            )
            # After readiness, so a joint-name mismatch fails the load instead of the first control step
            self._node.validate_element_orders(element_orders)
            policy = POLICIES[policy_type](checkpoint, kwargs or {}, transport)
            policy.reset()
        except Exception:
            if policy is not None:
                self._close_abandoned(policy)
            with self._lock:
                # Failed hot-swap stays PAUSED (never resume motion on the old policy);
                # failed cold load falls back to IDLE.
                if self._policy is not None:
                    self._sm.abort_to_paused()
                else:
                    self._sm.abort_load()
            raise

        self._commit_loaded_policy(policy, policy_type, checkpoint, contract)

    @staticmethod
    def _close_abandoned(policy: Policy) -> None:
        """Drop the sidecar session of a load that failed after opening it; never raises over the load's error."""
        try:
            policy.close()
        except Exception as e:
            logger.warning(f"Closing the failed load's sidecar session failed; it stays loaded until UnloadAll: {e}")

    def _commit_loaded_policy(
        self,
        policy: Policy,
        policy_type: str,
        checkpoint: str,
        contract: PolicyContract,
    ) -> None:
        """Swap in the newly built policy and its adapters; the caller holds the policy-lifecycle lock."""
        # Gate on what THIS policy reads, not the union the node subscribes to
        required_topics = contract.input_topics
        element_orders = element_orders_by_field(contract.state)
        with self._lock:
            # finish_load first: a concurrent move out of LOADING raises here, so we never
            # commit _policy inconsistently.
            self._sm.finish_load()
            # One commit for every contract-derived piece: _control_loop snapshots them together,
            # so it can never pair a new policy with the previous one's adapters or buffer sizing.
            previous_policy = self._policy
            self._policy = policy
            self._active = (policy_type, checkpoint)
            self._required_topics = tuple(required_topics)
            self._pause_reason = None
            self._obs_adapter = ObservationAdapter(contract.cameras, contract.state)
            self._node.set_element_orders(element_orders)
            self._remapper = ActionRemapping(contract.action)
            self._control_period = 1.0 / contract.policy.control_rate_hz
            self._buffer = BlendingActionBuffer(contract.action_buffer.chunk_size, contract.action_buffer.overlap)
        wiring = "\n".join(
            [f"  [state]  {segment.policy_key} -> {segment.topic}" for segment in contract.state]
            + [f"  [camera] {cam.policy_key} -> {cam.topic}" for cam in contract.cameras]
            + [f"  [action] {segment.policy_key} -> {segment.topic}" for segment in contract.action]
        )
        logger.info(f"Active wiring for {policy_type!r} (policy key -> topic):\n{wiring}")
        logger.info(
            f"Loaded policy {policy_type!r} checkpoint={checkpoint!r} at "
            f"{contract.policy.control_rate_hz} Hz; engine PAUSED"
        )
        # A hot-swap's replaced policy is otherwise never closed, leaking its sidecar session
        if previous_policy is not None:
            try:
                previous_policy.close()
            except Exception as e:
                logger.warning(f"Previous policy close failed during hot-swap; continuing with new policy: {e}")

    def start(self) -> None:
        """Acquire the coordinator and begin commanding the robot."""
        with self._coordinator_handshake("start"):
            with self._lock:
                if self._sm.state in (EngineState.STARTING, EngineState.RUNNING):
                    return
                if self._policy is None:
                    raise RuntimeError("no policy loaded")
                if not self._node.input_readiness(self._required_topics, self._config.checks.max_obs_age_s).ready:
                    raise RuntimeError("active policy inputs are missing or stale")
                policy = self._policy
                obs_adapter = self._obs_adapter
                remapper = self._remapper
                buffer = self._buffer
                if obs_adapter is None or remapper is None:
                    raise RuntimeError("Policy adapters are not initialized")
                buffer.clear()
                self._pause_reason = None
                self._sm.begin_start()

            try:
                policy.reset()
                # Probe: only its first action is used, as the pose the handshake syncs the arm to
                probe = policy.predict(obs_adapter.transform(self._node.read_raw()))
                commands = remapper.transform(probe.first_action())
                with self._holding_target(
                    commands,
                    self._config.checks.start_sync_timeout_s,
                    EngineState.STARTING,
                ):
                    # re-plan from the arrived pose after ~1 s of handshake
                    policy.reset()
                    initial_chunk = policy.predict(obs_adapter.transform(self._node.read_raw()))
                with self._lock:
                    # via the property: mypy would carry the narrowing above across the unlocked handshake
                    if self.state is not EngineState.STARTING:
                        raise RuntimeError(f"inference start cancelled in {self.state.value}")
                    non_following = self._node.coordinator.not_following()
                    if non_following:
                        raise RuntimeError(f"coordinator(s) left FOLLOWING before start committed: {non_following}")
                    buffer.push(initial_chunk)
                    self._sm.finish_start()
                    if self._loop_thread is None or not self._loop_thread.is_alive():
                        self._stop.clear()
                        self._loop_thread = threading.Thread(
                            target=self._control_loop, daemon=True, name="inference_loop"
                        )
                        self._loop_thread.start()
            except Exception:
                with self._lock:
                    buffer.clear()
                    if self.state is EngineState.STARTING:
                        self._sm.abort_start()
                self._release_coordinators("start")
                raise
        logger.info("Inference RUNNING")

    @contextlib.contextmanager
    def _policy_lifecycle(self, operation: str) -> Iterator[None]:
        """Serialize load/unload; refuses immediately rather than queueing behind a multi-second load."""
        if not self._policy_lifecycle_lock.acquire(blocking=False):
            raise EngineConflictError(f"{operation} rejected: another policy load/unload is in progress")
        try:
            yield
        finally:
            self._policy_lifecycle_lock.release()

    @contextlib.contextmanager
    def _coordinator_handshake(self, operation: str, wait_s: float = 0.0) -> Iterator[None]:
        """Serialize coordinator operations without silently queueing motion requests."""
        if not self._coordinator_handshake_lock.acquire(timeout=wait_s):
            raise RuntimeError(f"{operation} rejected: another coordinator operation is in progress")
        try:
            yield
        finally:
            self._coordinator_handshake_lock.release()

    def _release_coordinators(self, operation: str) -> None:
        """Return the coordinators to a non-commanding state after ``operation`` failed.

        Judged on re-sampled state, never on the service result: a trigger fans out to every
        coordinator, so a call that raises for one may still have released the arm that was moving.
        """
        states = self._node.coordinator.state_snapshot()
        # READY/IDLE never command, and AUTORECOVERY resolves itself to one of them
        if not any(s in _COMMANDING_COORDINATOR_STATES for s in states.values()):
            return
        # A whole station still FOLLOWING is holding the last target, exactly as pause() leaves it
        if set(states.values()) == {"FOLLOWING"}:
            return

        logger.warning(f"{operation} failed with coordinators {states}; releasing to READY")
        with contextlib.suppress(Exception):
            self._node.coordinator.get_ready()
        states = self._node.coordinator.state_snapshot()
        if "SYNCING" not in states.values():
            logger.info(f"Coordinators released after failed {operation}: {states}")
            return

        logger.warning(f"Coordinators still syncing after failed {operation}: {states}; stopping to abort the move")
        with contextlib.suppress(Exception):
            self._node.coordinator.stop()
        states = self._node.coordinator.state_snapshot()
        if "SYNCING" in states.values():
            logger.error(f"Coordinators may still be moving after failed {operation}: {states}")

    def pause(self) -> None:
        """Instantly stop commanding; keep the policy loaded.

        Safety action, so it never raises: ``safe_hold`` fires unconditionally and the SM
        only pauses from STARTING/RUNNING/PAUSED.
        """
        self._pause()

    def _pause(self, reason: str | None = None) -> None:
        """Pause, recording ``reason`` only if this call is what stopped a RUNNING engine."""
        with self._lock:
            self._buffer.clear()
            # A late automatic pause must not relabel an operator pause or one already explained
            if reason is not None and self._sm.state is EngineState.RUNNING:
                self._pause_reason = reason
            holding = self._sm.state in (EngineState.STARTING, EngineState.RESETTING)
            # Fall through illegal transitions (IDLE/LOADING to pause) to safe_hold
            with contextlib.suppress(TransitionNotAllowed):
                # From RESETTING pause aborts the in-flight reset; reset_robot sees the state change
                if self._sm.state is EngineState.RESETTING:
                    self._sm.abort_reset()
                else:
                    self._sm.pause()
            paused = self._sm.state is EngineState.PAUSED
        if holding:
            self._hold_cancel.set()
            self._node.coordinator.wake_waiters()
        self._node.safe_hold()
        if paused:
            logger.info("Inference PAUSED")

    def unload(self) -> None:
        """Pause, release the coordinator, and drop the policy.

        Refuses without side effects while a load/unload is in progress (retry once it finishes);
        raises when coordinator stop fails because the local policy release is not a complete unload.
        """
        stop_error: Exception | None = None
        with self._policy_lifecycle("unload"):
            self.pause()
            with self._coordinator_handshake("unload", _UNLOAD_COORDINATOR_WAIT_S):
                try:
                    self._node.coordinator.stop()
                except Exception as e:
                    stop_error = e
                    logger.error(f"Coordinator stop failed during unload: {e}")
                with self._lock:
                    policy = self._policy
                if policy is not None:
                    try:
                        policy.close()
                    except Exception as e:
                        logger.warning(f"Policy close failed during unload; continuing to IDLE: {e}")
                with self._lock:
                    self._policy = None
                    self._active = None
                    self._required_topics = ()
                    self._pause_reason = None
                    self._sm.unload()
        if stop_error is not None:
            raise RuntimeError(
                f"policy dropped and engine IDLE, but the coordinators were not stopped: {stop_error}"
            ) from stop_error
        logger.info("Policy unloaded; engine IDLE")

    def set_instruction(self, instruction: str) -> None:
        """Update the live instruction fed to the policy."""
        self._node.set_instruction(instruction)

    def reset_robot(self) -> None:
        """Move every configured teleop device to its home target and land PAUSED.

        Callable from RUNNING or PAUSED. Failure, timeout, or a concurrent pause lands PAUSED and
        raises (a pause as ``ResetInterruptedError``); an in-flight move-to-start is aborted, so the
        arms stop wherever the release caught them rather than continuing to home.
        """
        if self._config.reset is None:
            raise RuntimeError("reset-to-home is not configured (no inference.reset block)")
        with self._coordinator_handshake("reset"):
            with self._lock:
                if self._policy is None:
                    raise RuntimeError("no policy loaded")
                if not any(e.id == "begin_reset" for e in self._sm.allowed_events):
                    raise RuntimeError(f"cannot reset from {self._sm.state.value}")
                policy = self._policy
                self._sm.begin_reset()

            failure: Exception | None = None
            try:
                with self._holding_target(
                    self._home_commands(),
                    self._config.reset.sync_timeout_s,
                    EngineState.RESETTING,
                ):
                    pass
                policy.reset()
            except Exception as e:
                failure = e

            with self._lock:
                interrupted = self._sm.state is not EngineState.RESETTING
                if not interrupted:
                    if failure is None:
                        self._sm.finish_reset()
                    else:
                        self._sm.abort_reset()
            if failure is not None or interrupted:
                self._release_coordinators("reset")
        self._node.safe_hold()
        self._report_reset_outcome(failure, interrupted)

    @staticmethod
    def _report_reset_outcome(failure: Exception | None, interrupted: bool) -> None:
        """Log the reset's end and raise unless it completed."""
        # Checked first: a pause cancels the in-flight waits, so an interruption usually arrives as a failure too
        if interrupted:
            logger.info(f"reset-to-home interrupted by a pause; engine PAUSED ({failure or 'move completed'})")
            raise ResetInterruptedError("reset-to-home was interrupted; engine PAUSED") from failure
        if failure is not None:
            logger.opt(exception=failure).error(f"reset-to-home failed; engine PAUSED: {failure}")
            raise RuntimeError(f"reset-to-home failed; engine PAUSED: {failure}") from failure
        logger.info("Reset-to-home complete; engine PAUSED")

    def _home_commands(self) -> list[Command]:
        """Build one command per teleop device with a home vector (``null`` = don't home)."""
        if self._config.reset is None:
            raise RuntimeError("reset config missing; _home_commands must run under reset_robot")
        return [
            Command(
                topic=self._reset_targets[device_id].topic,
                message_type=self._reset_targets[device_id].message_type,
                values=np.asarray(values, dtype=np.float32),
            )
            for device_id, values in self._config.reset.home.items()
            if values is not None
        ]

    @contextlib.contextmanager
    def _holding_target(
        self,
        commands: list[Command],
        timeout_s: float,
        operation_state: EngineState,
    ) -> Iterator[None]:
        """Publish fixed commands until every coordinator FOLLOWs, then hold them for the body.

        The body runs with the republisher still alive: the follower controller fatals on a target
        that arrives after a >0.5 s publish gap, so a seconds-long predict must not silence the hold.
        """
        stop = threading.Event()

        def _republish() -> None:
            while not stop.wait(_SYNC_REPUBLISH_PERIOD_S):
                with self._lock:
                    if self._sm.state is not operation_state:
                        return
                self._node.publish(commands)

        self._hold_cancel.clear()
        self._raise_if_cancelled(operation_state)
        # A coordinator recovering from a robot fault rejects get_ready by design; wait it out so a
        # restart after AUTORECOVERY succeeds instead of failing the handshake
        self._node.coordinator.wait_until_recovered(self._config.checks.autorecovery_wait_s, self._hold_cancel)
        self._raise_if_cancelled(operation_state)
        # get_ready first: a target published into a still-active follower after an idle gap fails
        # its 0.5 s staleness check and shuts the controller node down
        self._node.coordinator.get_ready()
        self._node.publish(commands)
        republisher = threading.Thread(target=_republish, daemon=True, name="inference_sync")
        republisher.start()
        try:
            # Last cheap exit before the arm starts moving
            self._raise_if_cancelled(operation_state)
            self._node.coordinator.start_operating()
            self._node.coordinator.wait_for_following(timeout_s, self._hold_cancel)
            self._raise_if_cancelled(operation_state)
            yield
        finally:
            stop.set()
            republisher.join(timeout=1.0)

    def _raise_if_cancelled(self, operation_state: EngineState) -> None:
        """Raise when a pause moved the engine out of ``operation_state``."""
        with self._lock:
            if self._sm.state is not operation_state:
                raise RuntimeError(f"{operation_state.value.lower()} operation was cancelled")

    def _validate_reset_home_widths(self, contract: PolicyContract) -> None:
        """Reject a home vector whose width differs from the device's action segment."""
        if self._config.reset is None:
            return
        action_width_by_topic = {segment.topic: segment.width for segment in contract.action}
        for device_id, target in self._reset_targets.items():
            values = self._config.reset.home[device_id]
            if values is None:
                continue
            expected = action_width_by_topic.get(target.topic)
            if expected is None:
                raise ValueError(f"reset.home device {device_id!r}: contract has no action on {target.topic!r}")
            if len(values) != expected:
                raise ValueError(
                    f"reset.home device {device_id!r}: {len(values)} elements, contract action expects {expected}"
                )

    def _on_pause_signal(self, pause: bool) -> None:
        """Handle the ``/inference/pause`` Bool topic: True pauses, False is ignored."""
        if pause:
            self.pause()
            return
        # Resume moves the arm, so it stays behind the UI's confirm step on POST /inference/start
        logger.warning("Ignoring /inference/pause=false: resume only through POST /inference/start")

    def _on_coordinator_state(self, _namespace: str, _state: str) -> None:
        """Pause a running engine when any coordinator leaves FOLLOWING."""
        with self._lock:
            if self._sm.state is not EngineState.RUNNING:
                return
            non_following = self._node.coordinator.not_following()
        if non_following:
            self._pause_non_following(non_following)

    def _pause_non_following(self, non_following: dict[str, str]) -> None:
        """Pause because coordinators left FOLLOWING while the engine was commanding."""
        states = ", ".join(f"{namespace}={state}" for namespace, state in non_following.items())
        self._pause_automatically(f"coordinators left FOLLOWING: {states}")

    def _pause_automatically(self, reason: str) -> None:
        """Pause without an operator request, recording ``reason`` for the status endpoint."""
        logger.warning(f"Pausing inference: {reason}")
        self._pause(reason)

    def _control_loop(self) -> None:
        while not self._stop.is_set():
            step_start = time.monotonic()
            # One snapshot of everything load_policy commits together, so a hot-swap mid-loop
            # swaps the whole set at a tick boundary instead of mixing two policies' pieces.
            with self._lock:
                policy = self._policy
                obs_adapter = self._obs_adapter
                remapper = self._remapper
                buffer = self._buffer
                required_topics = self._required_topics
                period = self._control_period
                running = policy is not None and self._sm.state is EngineState.RUNNING
            if running and policy is not None and obs_adapter is not None and remapper is not None:
                try:
                    self._control_step(policy, obs_adapter, remapper, buffer, required_topics)
                except Exception as e:
                    logger.exception("Control step failed")
                    self._pause_automatically(f"control step failed: {e}")
            sleep_for = period - (time.monotonic() - step_start)
            if sleep_for > 0:
                time.sleep(sleep_for)

    def _control_step(
        self,
        policy: Policy,
        obs_adapter: ObservationAdapter,
        remapper: ActionRemapping,
        buffer: BlendingActionBuffer,
        required_topics: tuple[str, ...],
    ) -> None:
        # Before refill and drain alike: a buffered chunk replayed on a frozen sensor still moves the arm.
        # One snapshot drives both the pause and its reported cause, so a recovering topic can't blank it
        readiness = self._node.input_readiness(required_topics, self._config.checks.max_obs_age_s)
        if not readiness.ready:
            self._pause_automatically(f"policy inputs unavailable: {readiness.describe()}")
            return
        if buffer.needs_refill():
            raw = self._node.read_raw()
            obs = obs_adapter.transform(raw)
            buffer.push(policy.predict(obs))
        action = buffer.pop()
        commands = remapper.transform(action)
        # State callbacks are asynchronous, so the publish must be atomic with a fresh state check
        with self._lock:
            if self._sm.state is not EngineState.RUNNING:
                return
            non_following = self._node.coordinator.not_following()
            gap = self._node.publish_gap_s()
            gap_exceeded = gap is not None and gap >= _FOLLOWER_MAX_TARGET_GAP_S - _FOLLOWER_GAP_MARGIN_S
            if not non_following and not gap_exceeded:
                self._node.publish(commands)
                return
        if non_following:
            self._pause_non_following(non_following)
            return
        self._pause_automatically(
            f"control loop stalled: {gap:.2f} s since the last follower target, which the follower "
            f"rejects after {_FOLLOWER_MAX_TARGET_GAP_S} s"
        )

    def shutdown(self) -> None:
        """Stop the loop, best-effort unload the active policy, and close transports.

        Unload here is best-effort (never raises): a SIGKILL or an unreachable sidecar skips
        it entirely, so the next startup's ``unload_all_sidecars`` is the correctness backstop.
        """
        self._stop.set()
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=2.0)
        with self._lock:
            policy = self._policy
        if policy is not None:
            try:
                policy.close()
            except Exception as e:
                logger.warning(f"Policy close failed during shutdown; next startup's UnloadAll will catch it: {e}")
        for transport in self._transports.values():
            transport.close()

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import numpy as np
import pytest
from checkpoint_fixture import INTERFACE_DIGEST, checkpoint_manifest, publish
from pipeline_configs.ros_messages import ROSMessageType

from adapters.action_remapping import Command
from models.observation import ActionChunk
from policies.checkpoint_manifests import CheckpointIncompatibleError, CheckpointRefError
from services.action_buffer import BlendingActionBuffer
from services.inference_engine import EngineConflictError, InferenceEngine, ResetInterruptedError, _ResetTarget
from services.readiness import PolicyReadiness
from state_machine.engine import EngineState, EngineStateMachine


class _Policy:
    def __init__(self) -> None:
        self.reset_calls = 0
        self.close_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def predict(self, _observation: object) -> ActionChunk:
        return ActionChunk(actions={"arm": np.asarray([[1.0], [2.0]], dtype=np.float32)})

    def close(self) -> None:
        self.close_calls += 1


class _ObservationAdapter:
    @staticmethod
    def transform(raw: object) -> object:
        return raw


class _Remapper:
    @staticmethod
    def transform(action: object) -> list[object]:
        return [action]


class _Coordinator:
    def __init__(self) -> None:
        self.states = {"left": "FOLLOWING", "right": "FOLLOWING"}
        self.get_ready_error: Exception | None = None
        self.stop_error: Exception | None = None
        self.wait_error: Exception | None = None
        self.leave_following_after_wait = False
        self.wait_entered = threading.Event()
        self.release_following = threading.Event()
        self.recovery_waits: list[float] = []
        self.recovering = False
        self.recovery_entered = threading.Event()
        self.on_recovered: Callable[[], None] | None = None
        self.calls: list[str] = []

    def state_snapshot(self) -> dict[str, str]:
        return dict(self.states)

    def not_following(self) -> dict[str, str]:
        return {namespace: state for namespace, state in self.states.items() if state != "FOLLOWING"}

    def wait_until_recovered(self, timeout: float, cancel: threading.Event | None = None) -> None:
        self.recovery_waits.append(timeout)
        if self.recovering:
            self.recovery_entered.set()
            if not (cancel or threading.Event()).wait(timeout):
                raise RuntimeError("still recovering")
            raise RuntimeError("recovery wait cancelled")
        if self.on_recovered is not None:
            self.on_recovered()

    def get_ready(self) -> None:
        self.calls.append("get_ready")
        if self.get_ready_error is not None:
            raise self.get_ready_error
        self.states = dict.fromkeys(self.states, "READY")

    def start_operating(self) -> None:
        self.calls.append("start_operating")
        self.states = dict.fromkeys(self.states, "SYNCING")

    def wake_waiters(self) -> None:
        self.calls.append("wake_waiters")

    def stop(self) -> None:
        self.calls.append("stop")
        if self.stop_error is not None:
            raise self.stop_error
        self.states = dict.fromkeys(self.states, "IDLE")

    def wait_for_following(self, timeout: float, cancel: threading.Event | None = None) -> None:
        self.calls.append("wait_for_following")
        self.wait_entered.set()
        if self.wait_error is not None:
            raise self.wait_error
        deadline = time.monotonic() + timeout
        while not self.release_following.wait(0.01):
            if cancel is not None and cancel.is_set():
                raise RuntimeError("wait cancelled")
            if time.monotonic() > deadline:
                raise RuntimeError("timed out")
        self.states = dict.fromkeys(self.states, "FOLLOWING")
        if self.leave_following_after_wait:
            self.states["right"] = "AUTORECOVERY"


class _Node:
    def __init__(self, coordinator: _Coordinator) -> None:
        self.coordinator = coordinator
        self.holds = 0
        self.publications: list[list[object]] = []
        self.stale: set[str] = set()
        # Simulates a stale topic publishing again right after the step's readiness check
        self.recover_after_check = False
        self.ready_checks: list[tuple[tuple[str, ...], float]] = []
        self.publish_gap: float | None = None

    @staticmethod
    def read_raw() -> object:
        return object()

    def publish(self, commands: list[object]) -> None:
        self.publications.append(commands)

    def publish_gap_s(self) -> float | None:
        return self.publish_gap

    def safe_hold(self) -> None:
        self.holds += 1

    def input_readiness(self, topics: tuple[str, ...], max_age_s: float) -> PolicyReadiness:
        self.ready_checks.append((tuple(topics), max_age_s))
        readiness = PolicyReadiness(missing_topics=[], stale_topics=[(t, 1.0) for t in topics if t in self.stale])
        if self.recover_after_check:
            self.stale = set()
        return readiness

    @staticmethod
    def get_instruction() -> str:
        return "instruction from node"

    @staticmethod
    def validate_element_orders(_element_orders: object) -> None:
        return None

    @staticmethod
    def set_element_orders(_element_orders: object) -> None:
        return None


def _engine(coordinator: _Coordinator) -> tuple[InferenceEngine, _Policy, _Node]:
    policy = _Policy()
    node = _Node(coordinator)
    engine = InferenceEngine.__new__(InferenceEngine)
    engine._config = SimpleNamespace(
        checks=SimpleNamespace(
            start_sync_timeout_s=0.5, autorecovery_wait_s=1.0, max_obs_age_s=0.2, topic_ready_timeout_s=0.2
        ),
        reset=SimpleNamespace(home={}, sync_timeout_s=0.2),
        checkpoints_mount_dir="/checkpoints",
    )
    engine._node = node
    engine._policy = policy
    engine._active = ("pi05", "checkpoint")
    engine._required_topics = ("/camera", "/robot_state")
    engine._pause_reason = None
    engine._obs_adapter = _ObservationAdapter()
    engine._remapper = _Remapper()
    engine._reset_targets = {}
    engine._buffer = BlendingActionBuffer(chunk_size=2, overlap=0)
    engine._transports = {"pi05": SimpleNamespace(close=lambda: None)}
    engine._lock = threading.RLock()
    engine._coordinator_handshake_lock = threading.Lock()
    engine._hold_cancel = threading.Event()
    engine._policy_lifecycle_lock = threading.Lock()
    engine._sm = EngineStateMachine()
    engine._sm.begin_load()
    engine._sm.finish_load()
    engine._stop = threading.Event()
    engine._loop_thread = None
    return engine, policy, node


def test_instruction_delegates_to_node_snapshot() -> None:
    engine, _, _ = _engine(_Coordinator())

    assert engine.instruction == "instruction from node"


def test_running_pauses_when_a_coordinator_leaves_following() -> None:
    coordinator = _Coordinator()
    engine, _, node = _engine(coordinator)
    engine._sm.begin_start()
    engine._sm.finish_start()
    coordinator.states["right"] = "AUTORECOVERY"

    engine._on_coordinator_state("right", "AUTORECOVERY")

    assert engine.state is EngineState.PAUSED
    assert node.holds == 1
    assert engine.pause_reason == "coordinators left FOLLOWING: right=AUTORECOVERY"


def test_recovery_to_ready_does_not_resume() -> None:
    coordinator = _Coordinator()
    engine, _, _ = _engine(coordinator)
    engine._sm.begin_start()
    engine._sm.finish_start()

    coordinator.states["right"] = "AUTORECOVERY"
    engine._on_coordinator_state("right", "AUTORECOVERY")
    coordinator.states["right"] = "READY"
    engine._on_coordinator_state("right", "READY")

    assert engine.state is EngineState.PAUSED


def test_coordinator_idle_pauses_the_running_engine() -> None:
    coordinator = _Coordinator()
    engine, _, _ = _engine(coordinator)
    engine._sm.begin_start()
    engine._sm.finish_start()
    coordinator.states["left"] = "IDLE"

    engine._on_coordinator_state("left", "IDLE")

    assert engine.state is EngineState.PAUSED


def test_pause_signal_pauses_the_running_engine() -> None:
    engine, _, node = _engine(_Coordinator())
    engine._sm.begin_start()
    engine._sm.finish_start()

    engine._on_pause_signal(True)

    assert engine.state is EngineState.PAUSED
    assert node.holds == 1


def test_resume_signal_does_not_start_a_paused_engine() -> None:
    coordinator = _Coordinator()
    engine, _, node = _engine(coordinator)

    engine._on_pause_signal(False)

    assert engine.state is EngineState.PAUSED
    assert coordinator.calls == []
    assert node.publications == []


def test_start_cannot_commit_when_a_coordinator_left_following() -> None:
    coordinator = _Coordinator()
    coordinator.leave_following_after_wait = True
    engine, _, _ = _engine(coordinator)

    def release_following() -> None:
        coordinator.release_following.set()

    thread = threading.Thread(target=release_following)
    thread.start()
    with pytest.raises(RuntimeError, match="left FOLLOWING before start committed"):
        engine.start()
    thread.join(timeout=1.0)

    assert engine.state is EngineState.PAUSED
    # a FOLLOWING/AUTORECOVERY split is released to READY; nothing is syncing, so no stop
    assert coordinator.calls.count("get_ready") == 2
    assert "stop" not in coordinator.calls


def test_release_stops_a_coordinator_left_syncing_when_ready_is_unreachable() -> None:
    coordinator = _Coordinator()
    coordinator.states = dict.fromkeys(coordinator.states, "SYNCING")
    coordinator.get_ready_error = RuntimeError("get_ready failed")
    engine, _, _ = _engine(coordinator)

    engine._release_coordinators("start")

    assert coordinator.calls == ["get_ready", "stop"]


def test_release_leaves_a_healthy_following_station_alone() -> None:
    coordinator = _Coordinator()
    engine, _, _ = _engine(coordinator)

    engine._release_coordinators("start")

    assert coordinator.calls == []


def test_release_leaves_a_recovering_station_to_the_coordinator() -> None:
    coordinator = _Coordinator()
    coordinator.states = dict.fromkeys(coordinator.states, "AUTORECOVERY")
    engine, _, _ = _engine(coordinator)

    engine._release_coordinators("start")

    assert coordinator.calls == []


def test_release_ignores_a_partially_applied_get_ready() -> None:
    coordinator = _Coordinator()
    coordinator.states = {"left": "SYNCING", "right": "AUTORECOVERY"}
    engine, _, _ = _engine(coordinator)

    # get_ready raises for the recovering peer but still clears the arm that was moving
    def partial_get_ready() -> None:
        coordinator.calls.append("get_ready")
        coordinator.states["left"] = "READY"
        raise RuntimeError("Service returned failure for right")

    coordinator.get_ready = partial_get_ready  # type: ignore[method-assign]
    engine._release_coordinators("start")

    assert coordinator.calls == ["get_ready"]


def test_concurrent_coordinator_operation_is_rejected() -> None:
    coordinator = _Coordinator()
    engine, _, _ = _engine(coordinator)
    engine._coordinator_handshake_lock.acquire()

    with pytest.raises(RuntimeError, match="another coordinator operation is in progress"):
        engine.start()

    assert engine.state is EngineState.PAUSED


def test_reset_homes_grippers_with_the_arms() -> None:
    coordinator = _Coordinator()
    coordinator.release_following.set()
    engine, policy, node = _engine(coordinator)
    engine._reset_targets = {
        "left_arm": _ResetTarget("/left/arm", ROSMessageType.JOINT_STATE),
        "left_gripper": _ResetTarget("/left/gripper", ROSMessageType.FLOAT32),
        "right_gripper": _ResetTarget("/right/gripper", ROSMessageType.FLOAT32),
    }
    assert engine._config.reset is not None
    engine._config.reset.home = {"left_arm": [0.1, 0.2], "left_gripper": [1.0], "right_gripper": None}

    engine.reset_robot()

    commands = cast("list[Command]", node.publications[0])
    published = {(c.topic, c.message_type): c.values.tolist() for c in commands}
    assert published == {
        ("/left/arm", ROSMessageType.JOINT_STATE): pytest.approx([0.1, 0.2]),
        ("/left/gripper", ROSMessageType.FLOAT32): [1.0],
    }
    assert engine.state is EngineState.PAUSED
    assert policy.reset_calls == 1


def test_reset_failure_raises_and_lands_paused() -> None:
    coordinator = _Coordinator()
    coordinator.wait_error = RuntimeError("sync timed out")
    engine, _, _ = _engine(coordinator)

    with pytest.raises(RuntimeError, match="reset-to-home failed") as raised:
        engine.reset_robot()

    assert not isinstance(raised.value, ResetInterruptedError)
    assert engine.state is EngineState.PAUSED


def test_reset_timeout_aborts_the_in_flight_move_to_home() -> None:
    coordinator = _Coordinator()
    engine, _, _ = _engine(coordinator)

    with pytest.raises(RuntimeError, match="reset-to-home failed"):
        engine.reset_robot()

    # sync leaves the coordinators SYNCING; the release must abort that move, not leave it running
    assert coordinator.calls == ["get_ready", "start_operating", "wait_for_following", "get_ready"]
    assert coordinator.states == {"left": "READY", "right": "READY"}


def test_reset_cancelled_by_pause_raises() -> None:
    coordinator = _Coordinator()
    engine, _, _ = _engine(coordinator)
    errors: list[Exception] = []

    def run_reset() -> None:
        try:
            engine.reset_robot()
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=run_reset)
    thread.start()
    assert coordinator.wait_entered.wait(timeout=1.0)
    engine.pause()
    # under the 0.2 s sync timeout: the pause itself must end the move-to-home
    thread.join(timeout=0.1)

    assert not thread.is_alive()
    assert engine.state is EngineState.PAUSED
    assert len(errors) == 1
    assert isinstance(errors[0], ResetInterruptedError)
    assert "wait cancelled" in str(errors[0].__cause__)
    assert coordinator.states == {"left": "READY", "right": "READY"}


def test_pause_during_the_recovery_wait_ends_it_without_commanding_the_arm() -> None:
    # READY, so the failure release has no reason to call get_ready either
    coordinator = _Coordinator()
    coordinator.states = dict.fromkeys(coordinator.states, "READY")
    coordinator.recovering = True
    engine, _, node = _engine(coordinator)
    errors: list[Exception] = []

    def run_reset() -> None:
        try:
            engine.reset_robot()
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=run_reset)
    thread.start()
    assert coordinator.recovery_entered.wait(timeout=1.0)
    engine.pause()
    # under the 1 s recovery wait: the pause itself must end it
    thread.join(timeout=0.2)

    assert not thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], ResetInterruptedError)
    assert "get_ready" not in coordinator.calls
    assert node.publications == []


def test_pause_landing_as_the_recovery_wait_returns_commands_nothing() -> None:
    coordinator = _Coordinator()
    coordinator.states = dict.fromkeys(coordinator.states, "READY")
    engine, _, node = _engine(coordinator)
    coordinator.on_recovered = engine.pause

    with pytest.raises(ResetInterruptedError):
        engine.reset_robot()

    assert "get_ready" not in coordinator.calls
    assert node.publications == []


def test_reset_interrupted_after_sync_raises() -> None:
    coordinator = _Coordinator()
    coordinator.release_following.set()
    engine, policy, _ = _engine(coordinator)
    # pause lands between the sync's last state check and the reset's own, the only window
    # in which the move succeeded but the engine already left RESETTING
    policy.reset = engine.pause  # type: ignore[method-assign]

    with pytest.raises(ResetInterruptedError):
        engine.reset_robot()

    assert engine.state is EngineState.PAUSED


def test_unload_raises_when_coordinators_cannot_be_stopped() -> None:
    coordinator = _Coordinator()
    coordinator.stop_error = RuntimeError("stop unavailable")
    engine, policy, _ = _engine(coordinator)

    with pytest.raises(RuntimeError, match="coordinators were not stopped"):
        engine.unload()

    assert engine.state is EngineState.IDLE
    assert engine.active_policy is None
    assert policy.close_calls == 1


def test_unload_succeeds_when_coordinators_stop() -> None:
    coordinator = _Coordinator()
    engine, policy, _ = _engine(coordinator)

    engine.unload()

    assert engine.state is EngineState.IDLE
    assert policy.close_calls == 1


def test_unload_blocks_start_until_policy_is_dropped() -> None:
    coordinator = _Coordinator()
    engine, policy, _ = _engine(coordinator)
    close_entered = threading.Event()
    release_close = threading.Event()

    def close() -> None:
        close_entered.set()
        assert release_close.wait(timeout=1.0)
        policy.close_calls += 1

    policy.close = close  # type: ignore[method-assign]
    thread = threading.Thread(target=engine.unload)
    thread.start()
    assert close_entered.wait(timeout=1.0)

    with pytest.raises(RuntimeError, match="another coordinator operation is in progress"):
        engine.start()

    release_close.set()
    thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert engine.state is EngineState.IDLE
    assert policy.reset_calls == 0


def test_unload_refused_while_loading_without_side_effects() -> None:
    """A concurrent load must not have its policy closed or coordinators touched underneath it."""
    coordinator = _Coordinator()
    engine, policy, node = _engine(coordinator)
    engine._sm.begin_load()
    engine._policy_lifecycle_lock.acquire()

    with pytest.raises(EngineConflictError, match="another policy load/unload is in progress"):
        engine.unload()

    assert engine.state is EngineState.LOADING
    assert engine.active_policy == ("pi05", "checkpoint")
    assert policy.close_calls == 0
    assert coordinator.calls == []
    assert node.holds == 0


def test_load_refused_while_unloading() -> None:
    """An unload holding the lifecycle lock makes a racing load fail fast instead of interleaving."""
    engine, _, _ = _engine(_Coordinator())
    engine._policy_lifecycle_lock.acquire()

    with pytest.raises(EngineConflictError, match="another policy load/unload is in progress"):
        engine.load_policy("pi05", "new-checkpoint")

    assert engine.active_policy == ("pi05", "checkpoint")


def test_unload_releases_the_lifecycle_lock_for_a_later_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed unload must not wedge the lock and lock the operator out of every later load."""
    engine, _, _ = _engine(_Coordinator())
    monkeypatch.setattr("services.inference_engine._UNLOAD_COORDINATOR_WAIT_S", 0.01)
    engine._coordinator_handshake_lock.acquire()

    with pytest.raises(RuntimeError, match="another coordinator operation is in progress"):
        engine.unload()

    assert not engine._policy_lifecycle_lock.locked()


def test_unload_timeout_preserves_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    coordinator = _Coordinator()
    engine, policy, _ = _engine(coordinator)
    monkeypatch.setattr("services.inference_engine._UNLOAD_COORDINATOR_WAIT_S", 0.01)
    engine._coordinator_handshake_lock.acquire()

    with pytest.raises(RuntimeError, match="another coordinator operation is in progress"):
        engine.unload()

    assert engine.state is EngineState.PAUSED
    assert engine.active_policy == ("pi05", "checkpoint")
    assert policy.close_calls == 0


def test_shutdown_closes_the_active_policy() -> None:
    """Shutdown best-effort unloads the active policy so a clean stop never leaks its session."""
    coordinator = _Coordinator()
    engine, policy, _ = _engine(coordinator)

    engine.shutdown()

    assert policy.close_calls == 1


def test_shutdown_survives_a_policy_close_failure() -> None:
    """A sidecar that can't be reached at shutdown must not block the rest of teardown."""
    coordinator = _Coordinator()
    engine, policy, _ = _engine(coordinator)
    policy.close = MagicMock(side_effect=RuntimeError("sidecar unreachable"))  # type: ignore[method-assign]

    engine.shutdown()  # must not raise


def _patch_load_of(monkeypatch: pytest.MonkeyPatch, policy: _Policy) -> None:
    """Make ``load_policy("pi05", ...)`` build ``policy`` with every filesystem and readiness gate open."""
    fake_contract = SimpleNamespace(
        input_topics=(),
        state=(),
        cameras=(),
        action=(),
        action_buffer=SimpleNamespace(chunk_size=2, overlap=0),
        policy=SimpleNamespace(control_rate_hz=20.0),
    )
    monkeypatch.setattr("services.inference_engine.POLICIES", {"pi05": lambda *a, **k: policy})
    monkeypatch.setattr("services.inference_engine.load_policy_contract", lambda *a, **k: fake_contract)
    monkeypatch.setattr("services.inference_engine.check_topics_ready", lambda *a, **k: None)
    monkeypatch.setattr("os.path.exists", lambda _path: True)


def test_load_policy_closes_the_previous_policy_on_hot_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hot-swap must close the replaced policy so its sidecar session isn't leaked."""
    coordinator = _Coordinator()
    engine, previous_policy, _ = _engine(coordinator)
    new_policy = _Policy()
    _patch_load_of(monkeypatch, new_policy)

    engine.load_policy("pi05", "new-checkpoint")

    assert engine.active_policy == ("pi05", "new-checkpoint")
    assert previous_policy.close_calls == 1
    assert new_policy.close_calls == 0


def test_a_load_failing_after_its_session_opened_closes_that_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Otherwise the abandoned session pins its weights on the sidecar GPU until the engine restarts."""
    coordinator = _Coordinator()
    engine, previous_policy, _ = _engine(coordinator)
    new_policy = _Policy()
    new_policy.reset = MagicMock(side_effect=RuntimeError("reset failed"))  # type: ignore[method-assign]
    _patch_load_of(monkeypatch, new_policy)

    with pytest.raises(RuntimeError, match="reset failed"):
        engine.load_policy("pi05", "new-checkpoint")

    assert new_policy.close_calls == 1
    assert previous_policy.close_calls == 0
    assert engine.active_policy == ("pi05", "checkpoint")
    assert engine.state is EngineState.PAUSED


def test_a_failed_load_reports_its_own_error_when_the_cleanup_close_fails_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = _Coordinator()
    engine, _, _ = _engine(coordinator)
    new_policy = _Policy()
    new_policy.reset = MagicMock(side_effect=RuntimeError("reset failed"))  # type: ignore[method-assign]
    new_policy.close = MagicMock(side_effect=RuntimeError("sidecar unreachable"))  # type: ignore[method-assign]
    _patch_load_of(monkeypatch, new_policy)

    with pytest.raises(RuntimeError, match="reset failed"):
        engine.load_policy("pi05", "new-checkpoint")

    assert engine.state is EngineState.PAUSED


def test_load_is_refused_while_running_without_touching_the_running_policy(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, running_policy, _ = _engine(_Coordinator())
    engine._sm.begin_start()
    engine._sm.finish_start()
    loads = _load_into(engine, tmp_path, monkeypatch)
    publish(tmp_path / "gr00t" / "pick", checkpoint_manifest())

    with pytest.raises(EngineConflictError, match="pause"):
        engine.load_policy("gr00t", "pick")

    assert loads == []
    assert engine._sm.state is EngineState.RUNNING
    assert engine.active_policy == ("pi05", "checkpoint")
    assert running_policy.close_calls == 0


def _load_into(engine: InferenceEngine, checkpoints: object, monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Stub everything past the checkpoint check; the returned list records each sidecar load."""
    loads: list[object] = []
    fake_contract = SimpleNamespace(
        input_topics=(),
        state=(),
        cameras=(),
        action=(),
        action_buffer=SimpleNamespace(chunk_size=2, overlap=0),
        policy=SimpleNamespace(control_rate_hz=20.0),
    )
    engine._config.checkpoints_mount_dir = str(checkpoints)
    engine._transports["gr00t"] = SimpleNamespace(close=lambda: None)

    def new_policy(*args: object, **_kwargs: object) -> _Policy:
        loads.append(args)
        return _Policy()

    monkeypatch.setattr("services.inference_engine.POLICIES", {"gr00t": new_policy})
    monkeypatch.setattr("services.inference_engine.load_policy_contract", lambda *a, **k: fake_contract)
    monkeypatch.setattr("services.inference_engine.policy_interface_digest", lambda _contract: INTERFACE_DIGEST)
    monkeypatch.setattr("services.inference_engine.check_topics_ready", lambda *a, **k: None)
    return loads


def test_load_refuses_a_checkpoint_trained_on_another_interface_before_loading(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, previous_policy, _ = _engine(_Coordinator())
    loads = _load_into(engine, tmp_path, monkeypatch)
    publish(tmp_path / "gr00t" / "pick", checkpoint_manifest(interface_digest="sha256:" + "b" * 64))

    with pytest.raises(CheckpointIncompatibleError, match=r"another interface than config_contract_gr00t\.yml"):
        engine.load_policy("gr00t", "pick")

    assert loads == []
    assert engine.state is EngineState.PAUSED
    assert engine.active_policy == ("pi05", "checkpoint")
    assert previous_policy.close_calls == 0


def test_load_with_the_override_loads_a_checkpoint_trained_on_another_interface(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _, _ = _engine(_Coordinator())
    loads = _load_into(engine, tmp_path, monkeypatch)
    publish(tmp_path / "gr00t" / "pick", checkpoint_manifest(interface_digest="sha256:" + "b" * 64))

    engine.load_policy("gr00t", "pick", allow_contract_mismatch=True)

    assert len(loads) == 1
    assert engine.active_policy == ("gr00t", "pick")


@pytest.mark.parametrize("absolute", [False, True])
def test_load_refuses_a_ref_escaping_its_policy_staging_root_before_loading(
    tmp_path, monkeypatch: pytest.MonkeyPatch, absolute: bool
) -> None:
    engine, previous_policy, _ = _engine(_Coordinator())
    loads = _load_into(engine, tmp_path, monkeypatch)
    publish(tmp_path / "pi05" / "pick", checkpoint_manifest(policy_family="pi05"))
    (tmp_path / "gr00t").mkdir()
    ref = str(tmp_path / "pi05" / "pick") if absolute else "../pi05/pick"

    with pytest.raises(CheckpointRefError, match="outside"):
        engine.load_policy("gr00t", ref)

    assert loads == []
    assert engine.state is EngineState.PAUSED
    assert previous_policy.close_calls == 0


def test_load_accepts_a_legacy_checkpoint_without_a_manifest(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _, _ = _engine(_Coordinator())
    loads = _load_into(engine, tmp_path, monkeypatch)
    (tmp_path / "gr00t" / "run" / "checkpoints" / "001000").mkdir(parents=True)

    engine.load_policy("gr00t", "run/checkpoints/001000")

    assert len(loads) == 1
    assert engine.active_policy == ("gr00t", "run/checkpoints/001000")


def test_control_step_does_not_publish_after_pause_during_prediction() -> None:
    coordinator = _Coordinator()
    engine, policy, node = _engine(coordinator)
    engine._sm.begin_start()
    engine._sm.finish_start()

    def predict_and_pause(_observation: object) -> ActionChunk:
        engine.pause()
        return ActionChunk(actions={"arm": np.asarray([[1.0], [2.0]], dtype=np.float32)})

    policy.predict = predict_and_pause  # type: ignore[method-assign]
    _control_step(engine, policy)

    assert engine.state is EngineState.PAUSED
    assert node.publications == []


def _control_step(engine: InferenceEngine, policy: _Policy) -> None:
    engine._control_step(policy, engine._obs_adapter, engine._remapper, engine._buffer, engine._required_topics)


def _running_engine(coordinator: _Coordinator | None = None) -> tuple[InferenceEngine, _Policy, _Node]:
    engine, policy, node = _engine(coordinator or _Coordinator())
    engine._sm.begin_start()
    engine._sm.finish_start()
    return engine, policy, node


def test_control_step_checks_the_active_inputs_against_max_obs_age() -> None:
    engine, policy, node = _running_engine()

    _control_step(engine, policy)

    assert node.ready_checks == [(("/camera", "/robot_state"), 0.2)]
    assert len(node.publications) == 1


def test_control_step_pauses_instead_of_publishing_a_target_the_follower_would_reject() -> None:
    engine, policy, node = _running_engine()
    node.publish_gap = 0.5

    _control_step(engine, policy)

    assert engine.state is EngineState.PAUSED
    assert node.publications == []
    assert engine.pause_reason is not None
    assert "0.50 s since the last follower target" in engine.pause_reason


def test_control_step_publishes_within_the_follower_gap_limit() -> None:
    engine, policy, node = _running_engine()
    node.publish_gap = 0.3

    _control_step(engine, policy)

    assert engine.state is EngineState.RUNNING
    assert len(node.publications) == 1


def test_stale_input_pauses_before_refilling_the_buffer() -> None:
    engine, policy, node = _running_engine()
    predictions: list[object] = []
    policy.predict = predictions.append  # type: ignore[assignment,method-assign]
    node.stale = {"/camera"}

    _control_step(engine, policy)

    assert predictions == []
    assert node.publications == []
    assert node.holds == 1
    assert engine.state is EngineState.PAUSED


def test_stale_input_pauses_before_draining_a_buffered_chunk() -> None:
    engine, policy, node = _running_engine()
    _control_step(engine, policy)  # refills the 2-step chunk and drains one step
    node.stale = {"/robot_state"}

    _control_step(engine, policy)

    assert len(node.publications) == 1
    assert engine.state is EngineState.PAUSED


def test_stale_pause_reports_the_inputs_seen_by_the_failed_check() -> None:
    engine, policy, node = _running_engine()
    node.stale = {"/camera"}
    node.recover_after_check = True

    _control_step(engine, policy)

    assert engine.state is EngineState.PAUSED
    assert engine.pause_reason == "policy inputs unavailable: stale /camera (1.0 s)"


def test_control_step_failure_pauses_with_its_error_as_the_reason() -> None:
    engine, policy, _ = _running_engine()
    engine._control_period = 0.0

    def fail(_observation: object) -> ActionChunk:
        engine._stop.set()
        raise ValueError("sidecar unreachable")

    policy.predict = fail  # type: ignore[method-assign]
    engine._control_loop()

    assert engine.state is EngineState.PAUSED
    assert engine.pause_reason == "control step failed: sidecar unreachable"


def test_manual_pause_has_no_reason() -> None:
    engine, _, _ = _running_engine()

    engine.pause()

    assert engine.state is EngineState.PAUSED
    assert engine.pause_reason is None


def test_start_clears_the_previous_pause_reason() -> None:
    coordinator = _Coordinator()
    coordinator.release_following.set()
    engine, policy, node = _running_engine(coordinator)
    engine._loop_thread = SimpleNamespace(is_alive=lambda: True)
    node.stale = {"/camera"}
    _control_step(engine, policy)
    node.stale = set()

    engine.start()

    assert engine.state is EngineState.RUNNING
    assert engine.pause_reason is None


def test_late_automatic_pause_keeps_an_operator_pause_unexplained() -> None:
    engine, _, node = _running_engine()
    engine.pause()

    engine._pause_non_following({"right": "AUTORECOVERY"})

    assert engine.state is EngineState.PAUSED
    assert engine.pause_reason is None
    assert node.holds == 2

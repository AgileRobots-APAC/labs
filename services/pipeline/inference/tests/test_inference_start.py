from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from models.observation import ActionChunk
from services.action_buffer import BlendingActionBuffer
from services.inference_engine import InferenceEngine
from services.readiness import PolicyReadiness
from state_machine.engine import EngineState, EngineStateMachine


class _Policy:
    def __init__(self, chunk: ActionChunk) -> None:
        self.chunk = chunk
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def predict(self, _observation: object) -> ActionChunk:
        return self.chunk


class _ObservationAdapter:
    @staticmethod
    def transform(raw: object) -> object:
        return raw


class _Remapper:
    @staticmethod
    def transform(action: object) -> list[object]:
        return [action]


class _Coordinator:
    def __init__(self, *, wait_error: Exception | None = None) -> None:
        self.wait_entered = threading.Event()
        self.release_following = threading.Event()
        self.wait_error = wait_error
        self.get_ready_calls = 0
        self.stop_calls = 0
        self.wait_timeouts: list[float] = []
        self.recovery_waits: list[float] = []
        self.states = {"left": "IDLE"}

    def _set(self, state: str) -> None:
        self.states = dict.fromkeys(self.states, state)

    def wait_until_recovered(self, timeout: float, _cancel: threading.Event | None = None) -> None:
        self.recovery_waits.append(timeout)

    def get_ready(self) -> None:
        self.get_ready_calls += 1
        self._set("READY")

    def start_operating(self) -> None:
        self._set("SYNCING")

    def stop(self) -> None:
        self.stop_calls += 1
        self._set("IDLE")

    def state_snapshot(self) -> dict[str, str]:
        return dict(self.states)

    def not_following(self) -> dict[str, str]:
        return {namespace: state for namespace, state in self.states.items() if state != "FOLLOWING"}

    def wait_for_following(self, timeout: float, cancel: threading.Event | None = None) -> None:
        self.wait_timeouts.append(timeout)
        self.wait_entered.set()
        if self.wait_error is not None:
            raise self.wait_error
        deadline = time.monotonic() + timeout
        while not self.release_following.wait(0.01):
            if cancel is not None and cancel.is_set():
                raise RuntimeError("wait cancelled")
            if time.monotonic() > deadline:
                raise RuntimeError("timed out")
        self._set("FOLLOWING")

    @staticmethod
    def wake_waiters() -> None:
        return None


class _Node:
    def __init__(self, coordinator: _Coordinator) -> None:
        self.coordinator = coordinator
        self.publications: list[list[object]] = []
        self.ready = True

    @staticmethod
    def read_raw() -> object:
        return object()

    def publish(self, commands: list[object]) -> None:
        self.publications.append(commands)

    @staticmethod
    def publish_gap_s() -> float | None:
        return None

    def input_readiness(self, topics: tuple[str, ...], _max_age_s: float) -> PolicyReadiness:
        return PolicyReadiness(missing_topics=[] if self.ready else list(topics), stale_topics=[])


class _AliveThread:
    @staticmethod
    def is_alive() -> bool:
        return True


def _engine(coordinator: _Coordinator) -> tuple[InferenceEngine, _Policy, _Node]:
    chunk = ActionChunk(actions={"arm": np.array([[1.0, 2.0], [3.0, 4.0]])})
    policy = _Policy(chunk)
    node = _Node(coordinator)
    engine = InferenceEngine.__new__(InferenceEngine)
    engine._config = SimpleNamespace(
        checks=SimpleNamespace(start_sync_timeout_s=0.5, autorecovery_wait_s=1.0, max_obs_age_s=0.2)
    )
    engine._node = node
    engine._policy = policy
    engine._required_topics = ("/camera", "/robot_state")
    engine._obs_adapter = _ObservationAdapter()
    engine._remapper = _Remapper()
    engine._buffer = BlendingActionBuffer(chunk_size=2, overlap=0)
    engine._lock = threading.RLock()
    engine._coordinator_handshake_lock = threading.Lock()
    engine._hold_cancel = threading.Event()
    engine._sm = EngineStateMachine()
    engine._sm.begin_load()
    engine._sm.finish_load()
    engine._stop = threading.Event()
    engine._loop_thread = _AliveThread()
    return engine, policy, node


def test_start_holds_initial_action_until_all_coordinators_follow() -> None:
    coordinator = _Coordinator()
    engine, policy, node = _engine(coordinator)
    errors: list[Exception] = []

    thread = threading.Thread(target=lambda: _run_start(engine, errors))
    thread.start()
    assert coordinator.wait_entered.wait(timeout=1.0)
    time.sleep(0.12)

    assert engine.state is EngineState.STARTING
    assert len(node.publications) >= 2
    for commands in node.publications:
        np.testing.assert_array_equal(commands[0].values["arm"], [1.0, 2.0])

    coordinator.release_following.set()
    thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert errors == []
    assert engine.state is EngineState.RUNNING
    # once before the probe prediction, once to discard it before the committed chunk
    assert policy.reset_calls == 2
    assert coordinator.wait_timeouts == [0.5]
    assert coordinator.recovery_waits == [1.0]
    np.testing.assert_array_equal(engine._buffer.pop().values["arm"], [1.0, 2.0])


def test_start_failure_rolls_back_and_stays_paused() -> None:
    coordinator = _Coordinator(wait_error=RuntimeError("sync failed"))
    engine, _, _ = _engine(coordinator)

    with pytest.raises(RuntimeError, match="sync failed"):
        engine.start()

    assert engine.state is EngineState.PAUSED
    assert len(engine._buffer) == 0
    # once for the handshake, once to release the coordinator left SYNCING
    assert coordinator.get_ready_calls == 2
    assert coordinator.stop_calls == 0


def test_start_rejects_missing_or_stale_inputs() -> None:
    coordinator = _Coordinator()
    engine, policy, node = _engine(coordinator)
    node.ready = False

    with pytest.raises(RuntimeError, match="active policy inputs are missing or stale"):
        engine.start()

    assert engine.state is EngineState.PAUSED
    assert policy.reset_calls == 0
    assert coordinator.get_ready_calls == 0


def test_start_is_idempotent_while_running() -> None:
    coordinator = _Coordinator()
    engine, policy, node = _engine(coordinator)
    engine._sm.begin_start()
    engine._sm.finish_start()

    engine.start()

    assert policy.reset_calls == 0
    assert node.publications == []
    assert coordinator.get_ready_calls == 0


def test_pause_cancels_start_and_stops_fixed_publication() -> None:
    coordinator = _Coordinator()
    engine, _, node = _engine(coordinator)
    engine._node.safe_hold = lambda: None
    errors: list[Exception] = []

    thread = threading.Thread(target=lambda: _run_start(engine, errors))
    thread.start()
    assert coordinator.wait_entered.wait(timeout=1.0)
    time.sleep(0.08)

    engine.pause()
    publication_count = len(node.publications)
    # well inside the 0.5 s sync timeout: the pause must abort the wait, not let the move finish
    thread.join(timeout=0.2)
    assert not thread.is_alive()
    assert len(node.publications) == publication_count
    assert len(errors) == 1
    assert "cancelled" in str(errors[0])
    assert engine.state is EngineState.PAUSED
    assert len(engine._buffer) == 0
    # the release aborts the in-flight sync instead of leaving the arm SYNCING to the probe pose
    assert coordinator.states == {"left": "READY"}
    assert coordinator.get_ready_calls == 2


def test_pause_before_start_operating_never_moves_the_arm() -> None:
    coordinator = _Coordinator()
    engine, _, _ = _engine(coordinator)
    engine._node.safe_hold = lambda: None
    started_operating: list[bool] = []
    coordinator.start_operating = lambda: started_operating.append(True)  # type: ignore[method-assign]
    get_ready = coordinator.get_ready

    def pause_during_get_ready() -> None:
        get_ready()
        engine.pause()

    coordinator.get_ready = pause_during_get_ready  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="cancelled"):
        engine.start()

    assert started_operating == []
    assert engine.state is EngineState.PAUSED


def test_shared_synchronization_supports_resetting() -> None:
    coordinator = _Coordinator()
    engine, _, node = _engine(coordinator)
    engine._sm.begin_reset()
    errors: list[Exception] = []

    thread = threading.Thread(target=lambda: _run_synchronization(engine, [object()], EngineState.RESETTING, errors))
    thread.start()
    assert coordinator.wait_entered.wait(timeout=1.0)
    time.sleep(0.08)

    assert engine.state is EngineState.RESETTING
    assert len(node.publications) >= 2

    coordinator.release_following.set()
    thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert errors == []
    assert coordinator.wait_timeouts == [0.5]


def _run_start(engine: InferenceEngine, errors: list[Exception]) -> None:
    try:
        engine.start()
    except Exception as error:
        errors.append(error)


def _run_synchronization(
    engine: InferenceEngine,
    commands: list[object],
    operation_state: EngineState,
    errors: list[Exception],
) -> None:
    try:
        with engine._holding_target(commands, 0.5, operation_state):
            pass
    except Exception as error:
        errors.append(error)

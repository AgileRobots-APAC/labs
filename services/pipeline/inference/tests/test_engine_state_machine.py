"""Engine lifecycle state machine: the transitions that keep the robot safe.

The point of the machine (over a bare enum) is that illegal moves *raise* instead
of silently commanding the robot, so the tests here assert both the legal paths
and that the dangerous ones are refused.
"""

from __future__ import annotations

import pytest
from statemachine.exceptions import TransitionNotAllowed

from state_machine.engine import EngineState, EngineStateMachine


def test_starts_idle() -> None:
    """A fresh engine holds no policy and is IDLE."""
    sm = EngineStateMachine()
    assert sm.state is EngineState.IDLE
    assert sm.state.value == "IDLE"


@pytest.mark.parametrize("loaded", [False, True])
def test_begin_load_from_idle_or_paused(loaded: bool) -> None:
    """LOADING is reachable from IDLE (cold load) and PAUSED (hot-swap)."""
    sm = EngineStateMachine()
    if loaded:
        sm.begin_load()
        sm.finish_load()  # -> PAUSED
    sm.begin_load()
    assert sm.state is EngineState.LOADING


def test_begin_load_refused_while_running() -> None:
    """A hot-swap must follow a pause, so the robot is stopped before the policy changes."""
    sm = EngineStateMachine()
    sm.begin_load()
    sm.finish_load()
    sm.begin_start()
    sm.finish_start()
    with pytest.raises(TransitionNotAllowed):
        sm.begin_load()
    assert sm.state is EngineState.RUNNING


def test_finish_load_lands_paused() -> None:
    """A committed load always leaves the engine PAUSED, never RUNNING."""
    sm = EngineStateMachine()
    sm.begin_load()
    sm.finish_load()
    assert sm.state is EngineState.PAUSED


def test_abort_load_returns_to_idle() -> None:
    """A failed cold load commits nothing and returns to IDLE."""
    sm = EngineStateMachine()
    sm.begin_load()
    sm.abort_load()
    assert sm.state is EngineState.IDLE


def test_abort_to_paused_keeps_previous_policy_state() -> None:
    """A failed hot-swap returns to PAUSED (the prior policy survives)."""
    sm = EngineStateMachine()
    sm.begin_load()
    sm.finish_load()  # a policy is now loaded -> PAUSED
    sm.begin_load()  # hot-swap begins
    sm.abort_to_paused()
    assert sm.state is EngineState.PAUSED


def test_start_transitions_through_starting() -> None:
    """Starting is externally visible until synchronization completes."""
    sm = EngineStateMachine()
    with pytest.raises(TransitionNotAllowed):
        sm.begin_start()  # from IDLE
    sm.begin_load()
    with pytest.raises(TransitionNotAllowed):
        sm.begin_start()  # from LOADING
    sm.finish_load()
    sm.begin_start()
    assert sm.state is EngineState.STARTING
    sm.finish_start()
    assert sm.state is EngineState.RUNNING


def test_abort_start_lands_paused() -> None:
    sm = _to_paused()
    sm.begin_start()
    sm.abort_start()
    assert sm.state is EngineState.PAUSED


def test_pause_is_idempotent_and_stops_running() -> None:
    """pause works from RUNNING and again from PAUSED without raising."""
    sm = EngineStateMachine()
    sm.begin_load()
    sm.finish_load()
    sm.begin_start()
    sm.finish_start()
    sm.pause()
    assert sm.state is EngineState.PAUSED
    sm.pause()  # idempotent
    assert sm.state is EngineState.PAUSED


@pytest.mark.parametrize("state_setup", ["idle", "loading"])
def test_pause_refused_where_nothing_is_running(state_setup: str) -> None:
    """The engine wraps this refusal so pause stays a no-op from IDLE/LOADING."""
    sm = EngineStateMachine()
    if state_setup == "loading":
        sm.begin_load()
    with pytest.raises(TransitionNotAllowed):
        sm.pause()


def test_pause_cancels_starting() -> None:
    sm = _to_paused()
    sm.begin_start()
    sm.pause()
    assert sm.state is EngineState.PAUSED


def test_unload_from_paused_and_idle() -> None:
    """unload drops to IDLE from PAUSED and is a harmless self-loop from IDLE."""
    sm = EngineStateMachine()
    sm.begin_load()
    sm.finish_load()
    sm.unload()
    assert sm.state is EngineState.IDLE
    sm.unload()  # idle self-loop
    assert sm.state is EngineState.IDLE


def test_unload_refused_while_running_or_loading() -> None:
    """unload must be preceded by a pause; the engine calls pause() first."""
    sm = EngineStateMachine()
    sm.begin_load()
    with pytest.raises(TransitionNotAllowed):
        sm.unload()  # from LOADING
    sm.finish_load()
    sm.begin_start()
    sm.finish_start()
    with pytest.raises(TransitionNotAllowed):
        sm.unload()  # from RUNNING


def _to_paused() -> EngineStateMachine:
    """A fresh engine holds a loaded policy and is in PAUSED."""
    sm = EngineStateMachine()
    sm.begin_load()
    sm.finish_load()
    return sm


@pytest.mark.parametrize("from_running", [False, True])
def test_begin_reset_from_paused_and_running(from_running: bool) -> None:
    """reset-to-home is entered from either resting state, like begin_load."""
    sm = _to_paused()
    if from_running:
        sm.begin_start()
        sm.finish_start()  # -> RUNNING
    sm.begin_reset()
    assert sm.state is EngineState.RESETTING


def test_finish_reset_lands_paused() -> None:
    """A homed reset leaves the engine PAUSED."""
    sm = _to_paused()
    sm.begin_reset()
    sm.finish_reset()
    assert sm.state is EngineState.PAUSED


def test_abort_reset_lands_paused() -> None:
    """A failed/interrupted reset also lands PAUSED (arms held at the last target)."""
    sm = _to_paused()
    sm.begin_reset()
    sm.abort_reset()
    assert sm.state is EngineState.PAUSED


@pytest.mark.parametrize("state_setup", ["idle", "loading"])
def test_begin_reset_refused_outside_resting_states(state_setup: str) -> None:
    """reset-to-home never starts from IDLE or LOADING (no policy / mid-load)."""
    sm = EngineStateMachine()
    if state_setup == "loading":
        sm.begin_load()
    with pytest.raises(TransitionNotAllowed):
        sm.begin_reset()


def test_start_refused_while_resetting() -> None:
    """The arms are moving to home; start is illegal until the reset lands PAUSED."""
    sm = _to_paused()
    sm.begin_reset()
    with pytest.raises(TransitionNotAllowed):
        sm.begin_start()


@pytest.mark.parametrize("event", ["begin_load", "begin_reset", "unload"])
def test_conflicting_operations_refused_while_starting(event: str) -> None:
    sm = _to_paused()
    sm.begin_start()
    with pytest.raises(TransitionNotAllowed):
        getattr(sm, event)()

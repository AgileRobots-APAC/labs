"""Lifecycle state machine for the inference engine.

An explicit transition table so illegal moves (e.g. ``start`` while ``LOADING``)
raise ``TransitionNotAllowed`` instead of silently commanding the robot.

Scope: owns only the state and its legal transitions. Resource work (coordinator
handshake, policy construction, control-loop thread) stays in :class:`InferenceEngine`,
which fires these events under a lock that keeps them single-threaded. ``LOADING`` is
split into ``begin_load`` / ``finish_load`` so the multi-second load runs between them,
keeping pause/error responsive. ``STARTING`` similarly exposes fixed-action synchronization
and rejects conflicting load/reset operations. Hooks here stay pure (logging only): the machine
owns state, not resources.
"""

from __future__ import annotations

import enum

from loguru import logger
from statemachine import Event, State, StateMachine


class EngineState(enum.StrEnum):
    """Public lifecycle states of the engine (stable API/string contract)."""

    IDLE = "IDLE"
    LOADING = "LOADING"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    RESETTING = "RESETTING"


class EngineStateMachine(StateMachine):
    """Guards the engine lifecycle; enforces legal transitions."""

    idle = State(EngineState.IDLE.value, value=EngineState.IDLE.value, initial=True)
    loading = State(EngineState.LOADING.value, value=EngineState.LOADING.value)
    starting = State(EngineState.STARTING.value, value=EngineState.STARTING.value)
    running = State(EngineState.RUNNING.value, value=EngineState.RUNNING.value)
    paused = State(EngineState.PAUSED.value, value=EngineState.PAUSED.value)
    resetting = State(EngineState.RESETTING.value, value=EngineState.RESETTING.value)

    # IDLE (cold load) or PAUSED (hot-swap), never RUNNING: the operator stops the robot before its policy changes
    begin_load = Event(idle.to(loading) | paused.to(loading))
    # Commit a successfully built policy: a load always leaves the engine PAUSED.
    finish_load = Event(loading.to(paused))
    # Cold-load failure: no policy is committed, so fall back to IDLE.
    abort_load = Event(loading.to(idle))
    # Hot-swap failure: the previous policy survives, so return to PAUSED.
    abort_to_paused = Event(loading.to(paused))

    begin_start = Event(paused.to(starting))
    finish_start = Event(starting.to(running))
    abort_start = Event(starting.to(paused))
    # pause is idempotent so the safety path never has to branch on "already paused".
    pause = Event(starting.to(paused) | running.to(paused) | paused.to.itself())  # type: ignore[no-untyped-call]
    unload = Event(paused.to(idle) | idle.to.itself())  # type: ignore[no-untyped-call]

    begin_reset = Event(paused.to(resetting) | running.to(resetting))
    finish_reset = Event(resetting.to(paused))
    abort_reset = Event(resetting.to(paused))

    def after_transition(self, event: str, source: State, target: State) -> None:
        """Log every transition, mirroring the data-collection state machines."""
        logger.info(f"Engine state: {source.id} -> {target.id} [event: {event}]")

    @property
    def state(self) -> EngineState:
        """Return the current state as the public enum."""
        return EngineState(self.current_state_value)

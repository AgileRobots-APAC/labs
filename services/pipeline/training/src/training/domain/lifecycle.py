from __future__ import annotations

from .models import JobRecord, JobState

TERMINAL_STATES = frozenset(
    {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED, JobState.PUBLISH_FAILED, JobState.UNKNOWN}
)

# PUBLISHING starts once the trainer exits; UNKNOWN is lost track of, so nothing can count it
HOLDS_RESOURCES = frozenset({JobState.PENDING, JobState.SUBMITTED, JobState.RUNNING, JobState.CANCELLING})

# PUBLISHING and later: the trainer has exited, so there is no backend job left to stop
CANCELLABLE = frozenset({JobState.PENDING, JobState.SUBMITTED, JobState.RUNNING})

_TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    # Cancelled through CANCELLING: the backend job may already exist while submit is still in flight
    JobState.PENDING: frozenset({JobState.SUBMITTED, JobState.FAILED, JobState.CANCELLING, JobState.UNKNOWN}),
    JobState.SUBMITTED: frozenset(
        {JobState.RUNNING, JobState.CANCELLING, JobState.FAILED, JobState.CANCELLED, JobState.UNKNOWN}
    ),
    JobState.RUNNING: frozenset(
        {JobState.PUBLISHING, JobState.CANCELLING, JobState.FAILED, JobState.CANCELLED, JobState.UNKNOWN}
    ),
    JobState.PUBLISHING: frozenset({JobState.SUCCEEDED, JobState.PUBLISH_FAILED, JobState.UNKNOWN}),
    JobState.CANCELLING: frozenset({JobState.CANCELLED, JobState.FAILED, JobState.UNKNOWN}),
    JobState.PUBLISH_FAILED: frozenset({JobState.PUBLISHING}),
    JobState.SUCCEEDED: frozenset(),
    JobState.FAILED: frozenset(),
    JobState.CANCELLED: frozenset(),
    JobState.UNKNOWN: frozenset(),
}


def _reaching(target: JobState) -> frozenset[JobState]:
    reaching = {target}
    while grown := {state for state, targets in _TRANSITIONS.items() if targets & reaching} - reaching:
        reaching |= grown
    return frozenset(reaching)


# A job in these states may still publish, so a new job cannot take its output
MAY_PUBLISH = _reaching(JobState.PUBLISHING)


class IllegalJobTransition(ValueError):
    pass


def transition(record: JobRecord, target: JobState, **updates: object) -> JobRecord:
    if target not in _TRANSITIONS[record.state]:
        raise IllegalJobTransition(f"{record.state} -> {target}")
    return record.model_copy(update={"state": target, **updates})

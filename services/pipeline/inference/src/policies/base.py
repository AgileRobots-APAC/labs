"""The policy contract the engine depends on.

Supporting a new architecture means registering a loader that returns a ``Policy``
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from models.observation import (
    ActionChunk,
    ActionSpec,
    Observation,
    ObservationSpec,
)


@runtime_checkable
class Policy(Protocol):
    """A thin client to a model that always runs behind a sidecar transport.

    Only ``predict`` and ``reset`` are required by the prototype.
    ``observation_spec``/``action_spec`` are optional and power pre-flight checks
    once a policy derives its spec from the checkpoint.
    """

    def reset(self) -> None:
        """(Re)initialize temporal / server-side policy state."""
        ...

    def close(self) -> None:
        """Release sidecar-side resources for this session (frees the GPU on unload)."""
        ...

    def predict(self, obs: Observation) -> ActionChunk:
        """Return an action chunk shaped ``(T, D)`` per action key.

        For stateful models this fires every control tick and returns ``T = 1``.
        """
        ...

    def observation_spec(self) -> ObservationSpec:  # optional
        """Return the checkpoint's expected observation contract, if known."""
        ...

    def action_spec(self) -> ActionSpec:  # optional
        """Return the checkpoint's action contract, if known."""
        ...

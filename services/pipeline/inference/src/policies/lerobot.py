"""LeRobot-tier policy client (engine side).

A thin ``Policy`` client for the whole LeRobot policy tier. Model weights
live in the ``lerobot`` sidecar, reached over ``LocalServerTransport``. Chunk-producing policies
keep an internal queue server-side, re-initialized via ``reset()``.
"""

from __future__ import annotations

from models.observation import ActionChunk, ActionSpec, Observation, ObservationSpec
from policies.transport import LocalServerTransport


class LeRobotPolicy:
    """Stateful LeRobot-tier policy fronted by the sidecar transport."""

    def __init__(
        self,
        transport: LocalServerTransport,
        policy_type: str,
        checkpoint: str,
        kwargs: dict[str, str],
    ) -> None:
        """Load the policy on the sidecar and open a session.

        Args:
            transport: The gRPC transport to the shared ``lerobot`` sidecar.
            policy_type: LeRobot type / registry key (``gr00t``, ``pi05``, …), forwarded on Load.
            checkpoint: Staged checkpoint ref, relative to ``<checkpoints>/<policy_type>/``.
            kwargs: Per-model construction args forwarded to the sidecar (all string-valued).
        """
        self._transport = transport
        self._session_id = transport.load(policy_type, checkpoint, kwargs)

    def reset(self) -> None:
        """Re-initialize the server-side policy queue for this session."""
        self._transport.reset(self._session_id)

    def close(self) -> None:
        """Drop the sidecar session so its weights (GPU) are released."""
        self._transport.unload(self._session_id)

    def predict(self, obs: Observation) -> ActionChunk:
        """Run one step; returns the raw ``(T, D)`` action chunk for the buffer to drain."""
        return self._transport.predict(self._session_id, obs)

    def observation_spec(self) -> ObservationSpec:
        """Not derived yet; the checkpoint features own the contract."""
        raise NotImplementedError("lerobot observation spec source is deferred")

    def action_spec(self) -> ActionSpec:
        """Not derived yet; the checkpoint features own the contract."""
        raise NotImplementedError("lerobot action spec source is deferred")

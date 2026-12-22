"""Blending action buffer — ported from the monolith's ``BlendingActionQueue``.

Decouples *predict rate* from *control rate*: policies emit ``(T, D)`` chunks per
action key; the engine drains one action per control tick and only re-predicts
when the buffer runs low. On refill the overlapping tail of the old chunk is
blended with the head of the new one to remove chunk-boundary discontinuities.

A policy that replans every tick (T=1) sets ``chunk_size: 1`` and ``overlap: 0``: the buffer
degenerates to a pass-through, each push is a single action and ``needs_refill`` is always true.

On the other side, GR00T and other long planning policies emit longer chunks (T>1) and the engine
drains them at a higher control rate. A recommendation for this case is to set ``chunk_size`` to the
model's nominal horizon and ``overlap`` to a small fraction of it (e.g. 1/2) to reduce the number of
re-predicts while still blending across chunk boundaries.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from numpy.typing import NDArray

from models.observation import Action, ActionChunk


# The buffer uses a simplified 2-chunk crossfade, instead of N-chunk temporal ensemble: cheaper and
# identical for the main use case (overlap <= chunk_size/2 (at most two chunks overlap a step)).
class BlendingActionBuffer:
    """A per-key deque of scheduled actions with chunk-boundary blending."""

    def __init__(self, chunk_size: int = 16, overlap: int = 8) -> None:
        """Initialize the queue.

        Args:
            chunk_size: Nominal horizon ``T`` of an incoming chunk.
            overlap: Refill threshold and number of actions blended across a boundary.
        """
        if overlap < 0 or chunk_size <= 0:
            raise ValueError("chunk_size must be > 0 and overlap >= 0")
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._queues: dict[str, deque[NDArray[Any]]] = {}

    def needs_refill(self) -> bool:
        """Return True when the buffer is empty or at/below the overlap threshold."""
        if not self._queues:
            return True
        shortest = min(len(q) for q in self._queues.values())
        return shortest <= self._overlap

    def push(self, chunk: ActionChunk) -> None:
        """Append a chunk, blending its head into the residual tail per action key."""
        # A horizon != chunk_size silently degenerates blending: a T=1 source in a blend-configured
        # buffer keeps it empty at every push, so overlap never fires (looks like chunking, isn't).
        horizon = chunk.horizon()
        if horizon != self._chunk_size:
            raise ValueError(
                f"chunk horizon T={horizon} != configured chunk_size={self._chunk_size}; "
                "set chunk_size to the policy's actual horizon (e.g. 1 for a replan-every-tick source)"
            )
        for key, arr in chunk.actions.items():
            q = self._queues.setdefault(key, deque())
            if not q:
                q.extend(arr)
                continue
            blend_n = min(self._overlap, len(q), arr.shape[0])
            for i in range(blend_n):
                w = (i + 1) / (self._overlap + 1)  # ramp 0 -> 1
                q[i] = (1.0 - w) * q[i] + w * arr[i]
            q.extend(arr[blend_n:])

    def pop(self) -> Action:
        """Return one action (``(D,)`` per key) for this control tick."""
        if not self._queues or any(len(q) == 0 for q in self._queues.values()):
            raise IndexError("pop from an empty action buffer")
        return Action(values={key: q.popleft() for key, q in self._queues.items()})

    def clear(self) -> None:
        """Drop all scheduled actions (used on pause/abort)."""
        self._queues.clear()

    def __len__(self) -> int:
        """Return the shortest per-key queue length (0 when empty)."""
        if not self._queues:
            return 0
        return min(len(q) for q in self._queues.values())

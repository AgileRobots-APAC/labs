"""Action buffer: the two behaviours that actually matter for control.

1. A policy that replans every tick (``T = 1``) needs the buffer to degenerate
   to a lossless pass-through — never blend, never stall.
2. For chunk policies the buffer must hide chunk boundaries: the overlapping
   region ramps from the old chunk to the new one instead of stepping.
"""

from __future__ import annotations

import numpy as np
import pytest

from models.observation import ActionChunk
from services.action_buffer import BlendingActionBuffer


def test_single_step_chunks_pass_through_unchanged() -> None:
    """T=1 pushes drain in order with the exact values that went in."""
    q = BlendingActionBuffer(chunk_size=1, overlap=0)  # honest config for a replan-every-tick source

    q.push(ActionChunk(actions={"left_arm": np.array([[1.0, 2.0]])}))
    np.testing.assert_array_equal(q.pop().values["left_arm"], [1.0, 2.0])
    assert q.needs_refill()  # drained to empty -> refill every tick

    q.push(ActionChunk(actions={"left_arm": np.array([[3.0, 4.0]])}))
    np.testing.assert_array_equal(q.pop().values["left_arm"], [3.0, 4.0])


def test_first_action_returns_copied_first_row() -> None:
    chunk = ActionChunk(actions={"left_arm": np.array([[1.0, 2.0], [3.0, 4.0]])})

    first = chunk.first_action()
    np.testing.assert_array_equal(first.values["left_arm"], [1.0, 2.0])

    first.values["left_arm"][0] = 99.0
    np.testing.assert_array_equal(chunk.actions["left_arm"], [[1.0, 2.0], [3.0, 4.0]])


def test_horizon_mismatch_fails_loud() -> None:
    """A chunk whose horizon != chunk_size is rejected, not silently degenerated."""
    q = BlendingActionBuffer(chunk_size=16, overlap=8)
    with pytest.raises(ValueError, match="chunk_size"):
        q.push(ActionChunk(actions={"left_arm": np.array([[1.0, 2.0]])}))  # T=1 into a T=16 buffer


def test_overlap_blends_the_boundary_between_chunks() -> None:
    """The overlap window is a weighted ramp, not a hard cut, and the
    non-overlapping tail of the new chunk is appended verbatim."""
    q = BlendingActionBuffer(chunk_size=4, overlap=2)

    # Drain the first chunk down to the overlap threshold, then refill — the
    # realistic point at which ``needs_refill`` fires.
    q.push(ActionChunk(actions={"a": np.zeros((4, 1))}))
    q.pop()
    q.pop()
    assert q.needs_refill()
    q.push(ActionChunk(actions={"a": np.ones((4, 1))}))

    drained = [float(q.pop().values["a"][0]) for _ in range(len(q))]

    # First two are the blended overlap: strictly increasing, bounded by 0 and 1.
    assert 0.0 < drained[0] < drained[1] < 1.0
    # The remainder is the untouched tail of the second chunk.
    assert drained[2:] == [1.0, 1.0]

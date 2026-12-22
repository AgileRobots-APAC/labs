"""Keeps loaded weights out of full GC passes, whose ~0.25 s scan can push a Predict past the follower's 0.5 s gap."""

from __future__ import annotations

import gc
import threading
from collections.abc import Iterator
from contextlib import contextmanager

# A Load's settle() landing inside an Unload's thawed block would refreeze the weights being released
_lock = threading.Lock()


def settle() -> None:
    """Collect, then exempt every surviving object from later collections."""
    with _lock:
        _collect_and_freeze()


@contextmanager
def thawed() -> Iterator[None]:
    """Return frozen objects to the collector for the block, so what it drops is freed, then settle the rest."""
    with _lock:
        gc.unfreeze()
        try:
            yield
        finally:
            _collect_and_freeze()


def _collect_and_freeze() -> None:
    gc.collect()
    gc.freeze()

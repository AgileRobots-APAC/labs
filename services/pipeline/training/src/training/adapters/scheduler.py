from __future__ import annotations

import logging
import threading
from typing import Protocol

logger = logging.getLogger(__name__)


class ReconciliationTask(Protocol):
    def run_once(self) -> None: ...


class ReconciliationLoop:
    def __init__(self, task: ReconciliationTask, interval_seconds: float) -> None:
        self._task = task
        self._interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        # the first tick runs on the thread too, so startup never waits on a slow backend poll
        self._thread = threading.Thread(target=self._run, name="training-reconciler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval_seconds + 1)

    def _run(self) -> None:
        self._run_once_safely()
        while not self._stop.wait(self._interval_seconds):
            self._run_once_safely()

    def _run_once_safely(self) -> None:
        try:
            self._task.run_once()
        except Exception:
            # a transient backend error here must not kill startup or the only thread that refreshes job state
            logger.exception("Training reconciliation loop iteration failed")

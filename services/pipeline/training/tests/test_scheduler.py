from __future__ import annotations

import threading
import time

from training.adapters.scheduler import ReconciliationLoop


class FailingNTimes:
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def run_once(self) -> None:
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("could not connect to the endpoint")


def test_loop_survives_run_once_raising() -> None:
    task = FailingNTimes(failures=2)
    loop = ReconciliationLoop(task, interval_seconds=0.01)

    loop.start()
    try:
        deadline = time.monotonic() + 2
        while task.calls < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        loop.stop()

    assert task.calls >= 4


class BlockingTask:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.thread_name: str | None = None

    def run_once(self) -> None:
        self.thread_name = threading.current_thread().name
        self.entered.set()
        self.release.wait(timeout=5)


def test_start_returns_before_the_first_tick_finishes() -> None:
    task = BlockingTask()
    loop = ReconciliationLoop(task, interval_seconds=60)

    loop.start()
    try:
        assert task.entered.wait(timeout=2)
        assert not task.release.is_set()
        assert task.thread_name == "training-reconciler"
    finally:
        task.release.set()
        loop.stop()

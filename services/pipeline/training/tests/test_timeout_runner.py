from __future__ import annotations

import time

import pytest

from training.adapters.timeout import ThreadTimeoutRunner


def test_timeout_runner_returns_call_result() -> None:
    runner = ThreadTimeoutRunner(timeout_seconds=1)

    assert runner.call(lambda value: value + 1, 2) == 3


def test_timeout_runner_propagates_call_error() -> None:
    runner = ThreadTimeoutRunner(timeout_seconds=1)

    def fail() -> None:
        raise ValueError("invalid")

    with pytest.raises(ValueError, match="invalid"):
        runner.call(fail)


def test_timeout_runner_returns_control_without_waiting_for_stalled_call() -> None:
    runner = ThreadTimeoutRunner(timeout_seconds=0.01)
    started = time.monotonic()

    def slow_call() -> None:
        time.sleep(1)

    with pytest.raises(TimeoutError, match="slow_call"):
        runner.call(slow_call)

    assert time.monotonic() - started < 0.2

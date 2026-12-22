"""A failing subscription callback must not escape into the executor, which would end the spin thread."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from loguru import logger

from ros2.callback_isolation import isolated


@pytest.fixture
def errors() -> Iterator[list[str]]:
    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="ERROR")
    yield messages
    logger.remove(sink)


def _reject_negative(received: list[int]):
    def callback(msg: int) -> None:
        if msg < 0:
            raise ValueError("cannot decode")
        received.append(msg)

    return callback


def test_a_failing_callback_does_not_raise_and_later_messages_still_arrive(errors: list[str]) -> None:
    received: list[int] = []
    guarded = isolated("/camera", _reject_negative(received))

    guarded(-1)
    guarded(7)

    assert received == [7]
    assert len(errors) == 1
    assert "/camera" in errors[0]


def test_a_repeating_failure_is_logged_once_until_the_callback_recovers(errors: list[str]) -> None:
    guarded = isolated("/camera", _reject_negative([]))

    guarded(-1)
    guarded(-1)
    assert len(errors) == 1

    guarded(1)
    guarded(-1)
    assert len(errors) == 2

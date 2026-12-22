"""Exception isolation for subscription callbacks, independent of ``rclpy``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from loguru import logger


def isolated(label: str, callback: Callable[[Any], None]) -> Callable[[Any], None]:
    """Wrap ``callback`` so its exceptions are logged instead of raised.

    An exception escaping a callback ends ``executor.spin()``, and with it every other subscription.
    A failure that repeats on each message is logged once, then again only after the callback recovers.
    """
    failing = False

    def guarded(msg: Any) -> None:  # noqa: ANN401 - the message type is the subscription's
        nonlocal failing
        try:
            callback(msg)
        except Exception:
            if not failing:
                logger.exception(f"Subscription callback for {label} failed; dropping its messages until it recovers")
            failing = True
        else:
            failing = False

    return guarded

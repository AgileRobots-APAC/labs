"""Pre-flight checks. Prototype scope: topic-readiness only.

Observation/action space diffing is deferred until policies derive a spec from the
checkpoint; this module only asserts every required sensor/state topic is publishing
before the engine is allowed to start commanding the robot.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from ros2.node import EngineNode


class TopicsNotReadyError(RuntimeError):
    """Raised when required topics have no publisher within the timeout."""


def check_topics_ready(
    node: EngineNode,
    required_topics: Sequence[str],
    timeout_s: float,
    max_age_s: float,
    poll_s: float = 0.2,
) -> None:
    """Block until every topic in ``required_topics`` is streaming a recent message, or raise.

    A topic counts as ready only if its latest message is newer than ``max_age_s``. The caller
    passes the topics the policy being loaded needs, not everything the node subscribes to.

    Raises:
        TopicsNotReadyError: If some required topics are missing or stale at timeout.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if node.input_readiness(required_topics, max_age_s).ready:
            logger.info("Topic-readiness check passed")
            return
        time.sleep(poll_s)
    readiness = node.input_readiness(required_topics, max_age_s)
    raise TopicsNotReadyError(
        f"Required topics not ready after {timeout_s}s: "
        f"missing={readiness.missing_topics}, stale={readiness.stale_topics}"
    )

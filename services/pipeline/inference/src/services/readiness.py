"""Per-policy topic readiness and the rule for when a /readyz result is worth logging."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_UNSET = object()


@dataclass(frozen=True)
class PolicyReadiness:
    """A policy's input topics that have never published or have gone stale, as (topic, age_s)."""

    missing_topics: list[str]
    stale_topics: list[tuple[str, float]]

    @property
    def ready(self) -> bool:
        """Whether every input topic is publishing recently."""
        return not self.missing_topics and not self.stale_topics

    def reason(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Identify why the policy is not ready, ignoring stale ages since they drift on every poll."""
        return tuple(self.missing_topics), tuple(t for t, _ in self.stale_topics)

    def describe(self) -> str:
        """Summarize the unavailable topics in one operator-facing line."""
        groups = [
            f"missing {', '.join(self.missing_topics)}" if self.missing_topics else "",
            f"stale {', '.join(f'{t} ({age} s)' for t, age in self.stale_topics)}" if self.stale_topics else "",
        ]
        return "; ".join(g for g in groups if g)

    def as_dict(self) -> dict[str, object]:
        """Serialize to the /readyz per-policy shape."""
        return {"ready": self.ready, "missing_topics": self.missing_topics, "stale_topics": self.stale_topics}


def topic_readiness(
    last_seen: Mapping[str, float], topics: Sequence[str], max_age_s: float, now: float
) -> PolicyReadiness:
    """Classify ``topics`` against when each last published, as one consistent snapshot at ``now``."""
    return PolicyReadiness(
        missing_topics=[t for t in topics if t not in last_seen],
        stale_topics=[
            (t, round(now - last_seen[t], 2)) for t in topics if t in last_seen and now - last_seen[t] > max_age_s
        ],
    )


def is_ready(active_type: str | None, policies: Mapping[str, PolicyReadiness]) -> bool:
    """Whether a policy is loaded and its inputs are ready."""
    return active_type is not None and policies[active_type].ready


class ReadinessChangeFilter:
    """Passes a readiness result only when it differs from the last, since the UI polls /readyz."""

    def __init__(self) -> None:
        """Start with no result seen, so the first one always passes."""
        self._lock = threading.Lock()
        self._last: object = _UNSET

    def changed(self, active_type: str | None, policies: Mapping[str, PolicyReadiness]) -> bool:
        """Record this result and return whether its readiness or not-ready reason changed."""
        key = (
            None
            if is_ready(active_type, policies)
            else (active_type, tuple(sorted((k, v.reason()) for k, v in policies.items())))
        )
        with self._lock:
            if key == self._last:
                return False
            self._last = key
            return True

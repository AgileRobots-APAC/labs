"""Shared shaping of per-episode import violations."""

from __future__ import annotations

VIOLATION_LIMIT = 5


def first_violations(violations: list[str], limit: int = VIOLATION_LIMIT) -> list[str]:
    """The first `limit` per-episode violations: a broken dataset breaks most episodes alike, so a few say enough."""
    more = len(violations) - limit
    return violations[:limit] + ([f"... and {more} more"] if more > 0 else [])

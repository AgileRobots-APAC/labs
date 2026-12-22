from __future__ import annotations

from typing import Any

_OBS_STATE = "observation.state"
_ACTION = "action"


def has_genuine_quantile_stats(stats: dict[str, Any]) -> bool:
    """True if meta/stats.json has non-degenerate q01/q99 for state and action.

    A missing key or the dataset builder's zero-filled placeholder collapses q01 to
    q99; real per-dimension state/action stats never do.
    """
    for feature in (_OBS_STATE, _ACTION):
        feature_stats = stats.get(feature)
        if not isinstance(feature_stats, dict):
            return False
        q01, q99 = feature_stats.get("q01"), feature_stats.get("q99")
        if not isinstance(q01, list) or not isinstance(q99, list) or q01 == q99:
            return False
    return True

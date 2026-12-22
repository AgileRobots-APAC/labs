"""InferenceEngine.unload_all_sidecars: startup cleanup for sessions orphaned by a crash/restart.

The engine always starts IDLE, so any sidecar session at startup belongs to no in-memory policy.
Fakes the transports directly; no gRPC channel involved.
"""

from __future__ import annotations

from services.inference_engine import InferenceEngine


class _FakeTransport:
    def __init__(self, error: Exception | None = None, dropped: int = 0) -> None:
        self.error = error
        self.dropped = dropped
        self.unload_all_calls = 0

    def unload_all(self) -> int:
        self.unload_all_calls += 1
        if self.error is not None:
            raise self.error
        return self.dropped


def _engine_with_transports(transports: dict[str, _FakeTransport]) -> InferenceEngine:
    engine = InferenceEngine.__new__(InferenceEngine)
    engine._transports = transports  # type: ignore[assignment]
    return engine


def test_unload_all_sidecars_calls_every_distinct_transport_once() -> None:
    """A transport shared by two policy types (lerobot) is only asked to unload once."""
    lerobot = _FakeTransport()
    other = _FakeTransport()
    engine = _engine_with_transports({"gr00t": lerobot, "pi05": lerobot, "other": other})

    engine.unload_all_sidecars()

    assert lerobot.unload_all_calls == 1
    assert other.unload_all_calls == 1


def test_unload_all_sidecars_is_best_effort_across_transports() -> None:
    """One sidecar being unreachable must not stop the others from being cleared."""
    broken = _FakeTransport(error=RuntimeError("unavailable"))
    healthy = _FakeTransport()
    engine = _engine_with_transports({"other": broken, "gr00t": healthy})

    engine.unload_all_sidecars()  # must not raise

    assert broken.unload_all_calls == 1
    assert healthy.unload_all_calls == 1


def test_unload_all_sidecars_tolerates_multiple_orphaned_sessions() -> None:
    """More than one leftover session (e.g. from a hot-swap that predates the close fix) is fine."""
    lerobot = _FakeTransport(dropped=3)
    engine = _engine_with_transports({"gr00t": lerobot, "pi05": lerobot})

    engine.unload_all_sidecars()  # must not raise

    assert lerobot.unload_all_calls == 1

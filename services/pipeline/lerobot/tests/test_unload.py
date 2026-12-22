"""PolicyServicer.Unload: session teardown that frees the session's VRAM.

Each session owns its own wrapper (weights), so Unload closes the popped wrapper regardless of how
many sessions remain. It must be idempotent for an unknown/already-gone session so an engine
retrying after a sidecar restart never wedges. Fake wrappers; no gRPC channel or GPU involved.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import inference_pb2
from server import PolicyServicer


def _servicer() -> PolicyServicer:
    """A servicer with a mocked config (Unload never reads it)."""
    return PolicyServicer(MagicMock())


def test_unload_closes_the_session_wrapper() -> None:
    """Removing a session frees its VRAM by closing that session's wrapper."""
    servicer = _servicer()
    wrapper = MagicMock()
    servicer._sessions["sess-1"] = wrapper

    reply = servicer.Unload(inference_pb2.UnloadRequest(session_id="sess-1"), MagicMock())

    assert reply.ok
    assert "sess-1" not in servicer._sessions
    wrapper.close.assert_called_once()


def test_unload_leaves_other_sessions_untouched() -> None:
    """Unloading one session neither drops nor closes another live session."""
    servicer = _servicer()
    keep = MagicMock()
    servicer._sessions["sess-1"] = MagicMock()
    servicer._sessions["sess-2"] = keep

    reply = servicer.Unload(inference_pb2.UnloadRequest(session_id="sess-1"), MagicMock())

    assert reply.ok
    assert "sess-2" in servicer._sessions
    keep.close.assert_not_called()


def test_unload_unknown_session_is_noop() -> None:
    """An unknown/already-gone session returns ok=False and closes nothing."""
    servicer = _servicer()

    reply = servicer.Unload(inference_pb2.UnloadRequest(session_id="ghost"), MagicMock())

    assert not reply.ok


def test_unload_all_closes_every_session() -> None:
    """UnloadAll drops and closes every live session, regardless of count."""
    servicer = _servicer()
    first, second = MagicMock(), MagicMock()
    servicer._sessions["sess-1"] = first
    servicer._sessions["sess-2"] = second

    reply = servicer.UnloadAll(inference_pb2.UnloadAllRequest(), MagicMock())

    assert reply.ok
    assert reply.sessions_dropped == 2
    assert servicer._sessions == {}
    first.close.assert_called_once()
    second.close.assert_called_once()


def test_unload_all_with_no_sessions_is_a_noop() -> None:
    """UnloadAll on an already-empty sidecar succeeds trivially."""
    servicer = _servicer()

    reply = servicer.UnloadAll(inference_pb2.UnloadAllRequest(), MagicMock())

    assert reply.ok
    assert reply.sessions_dropped == 0


def test_unload_all_reports_partial_failure() -> None:
    """A session whose close() raises still counts as dropped from the table, but the reply flags it."""
    servicer = _servicer()
    good, bad = MagicMock(), MagicMock()
    bad.close.side_effect = RuntimeError("close failed")
    servicer._sessions["sess-1"] = good
    servicer._sessions["sess-2"] = bad

    reply = servicer.UnloadAll(inference_pb2.UnloadAllRequest(), MagicMock())

    assert not reply.ok
    assert reply.sessions_dropped == 2
    assert servicer._sessions == {}

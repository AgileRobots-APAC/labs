"""LocalServerTransport.unload: the client half of session teardown.

The transport is the only gRPC seam. These tests inject a fake stub/pb so the
Unload request/response contract (raise on !ok) is checked without opening a
channel or generating stubs.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from policies.transport import LocalServerTransport


@dataclass
class _UnloadRequest:
    session_id: str


@dataclass
class _UnloadAllRequest:
    pass


@dataclass
class _UnloadReply:
    ok: bool
    message: str = ""


@dataclass
class _UnloadAllReply:
    ok: bool
    message: str = ""
    sessions_dropped: int = 0


class _FakePb:
    UnloadRequest = _UnloadRequest
    UnloadAllRequest = _UnloadAllRequest


class _FakeStub:
    """Returns a preset reply and records the request it received."""

    def __init__(self, reply: _UnloadReply, unload_all_reply: _UnloadAllReply | None = None) -> None:
        self._reply = reply
        self._unload_all_reply = unload_all_reply
        self.request: _UnloadRequest | None = None
        self.unload_all_kwargs: dict[str, object] | None = None

    def Unload(self, request: _UnloadRequest, timeout: float | None = None) -> _UnloadReply:  # noqa: N802
        self.request = request
        return self._reply

    def UnloadAll(self, request: _UnloadAllRequest, timeout: float | None = None) -> _UnloadAllReply:  # noqa: N802
        self.unload_all_kwargs = {"request": request, "timeout": timeout}
        assert self._unload_all_reply is not None
        return self._unload_all_reply


def _transport_with_stub(stub: _FakeStub) -> LocalServerTransport:
    """Build a transport with the channel already 'open' (stub/pb injected)."""
    transport = LocalServerTransport("localhost:50252", load_timeout_s=1.0, predict_timeout_s=1.0)
    transport._stub = stub  # type: ignore[attr-defined]
    transport._pb = _FakePb()  # type: ignore[attr-defined]
    return transport


def test_unload_sends_session_id() -> None:
    """A successful Unload forwards the session id and returns without raising."""
    stub = _FakeStub(_UnloadReply(ok=True))
    transport = _transport_with_stub(stub)

    session_id = "sess-42"
    transport.unload(session_id)

    assert stub.request is not None
    assert stub.request.session_id == session_id


def test_unload_raises_on_sidecar_failure() -> None:
    """A !ok reply surfaces the sidecar message as a RuntimeError."""
    stub = _FakeStub(_UnloadReply(ok=False, message="unknown session"))
    transport = _transport_with_stub(stub)

    with pytest.raises(RuntimeError, match="unknown session"):
        transport.unload("sess-gone")


def test_unload_all_sends_a_bounded_timeout() -> None:
    """A successful UnloadAll returns the dropped count and bounds the RPC with a deadline."""
    stub = _FakeStub(_UnloadReply(ok=True), unload_all_reply=_UnloadAllReply(ok=True, sessions_dropped=2))
    transport = _transport_with_stub(stub)

    dropped = transport.unload_all()

    assert dropped == 2
    assert stub.unload_all_kwargs is not None
    assert stub.unload_all_kwargs["timeout"] is not None


def test_unload_all_raises_on_sidecar_failure() -> None:
    """A !ok UnloadAll reply surfaces the sidecar message as a RuntimeError."""
    stub = _FakeStub(_UnloadReply(ok=True), unload_all_reply=_UnloadAllReply(ok=False, message="stop failed"))
    transport = _transport_with_stub(stub)

    with pytest.raises(RuntimeError, match="stop failed"):
        transport.unload_all()

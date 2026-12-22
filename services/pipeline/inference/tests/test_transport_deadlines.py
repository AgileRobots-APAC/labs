"""Every sidecar RPC carries a deadline, so a hung sidecar surfaces as an error instead of a blocked engine."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from configs.inference import PolicyEndpointConfig
from models.observation import Observation
from policies.registry import sidecar_transports
from policies.transport import LocalServerTransport

_PREDICT_TIMEOUT_S = 2.5
_LOAD_TIMEOUT_S = 90.0


class _RecordingStub:
    """Replies ok to every RPC and records the deadline each was sent with."""

    def __init__(self) -> None:
        self.timeouts: dict[str, float | None] = {}

    def _record(self, rpc: str, timeout: float | None) -> SimpleNamespace:
        self.timeouts[rpc] = timeout
        return SimpleNamespace(ok=True, message="", session_id="sess-1", action={})

    def Load(self, _request: object, timeout: float | None = None) -> SimpleNamespace:  # noqa: N802
        return self._record("Load", timeout)

    def Reset(self, _request: object, timeout: float | None = None) -> SimpleNamespace:  # noqa: N802
        return self._record("Reset", timeout)

    def Unload(self, _request: object, timeout: float | None = None) -> SimpleNamespace:  # noqa: N802
        return self._record("Unload", timeout)

    def Predict(self, _request: object, timeout: float | None = None) -> SimpleNamespace:  # noqa: N802
        return self._record("Predict", timeout)


def _request(**fields: object) -> SimpleNamespace:
    return SimpleNamespace(**fields)


def _wire(transport: LocalServerTransport) -> _RecordingStub:
    stub = _RecordingStub()
    transport._stub = stub  # type: ignore[attr-defined]
    transport._pb = SimpleNamespace(  # type: ignore[attr-defined]
        LoadRequest=_request, ResetRequest=_request, UnloadRequest=_request, PredictRequest=_request
    )
    return stub


@pytest.fixture
def wired() -> tuple[LocalServerTransport, _RecordingStub]:
    transport = LocalServerTransport(
        "localhost:50252", load_timeout_s=_LOAD_TIMEOUT_S, predict_timeout_s=_PREDICT_TIMEOUT_S
    )
    return transport, _wire(transport)


def test_predict_is_bounded_by_the_configured_deadline(wired: tuple[LocalServerTransport, _RecordingStub]) -> None:
    transport, stub = wired

    transport.predict("sess-1", Observation(instruction="pick"))

    assert stub.timeouts == {"Predict": _PREDICT_TIMEOUT_S}


def test_session_lifecycle_calls_are_each_bounded(wired: tuple[LocalServerTransport, _RecordingStub]) -> None:
    transport, stub = wired

    transport.load("gr00t", "pick", {})
    transport.reset("sess-1")
    transport.unload("sess-1")

    assert set(stub.timeouts) == {"Load", "Reset", "Unload"}
    assert all(timeout is not None and timeout > 0 for timeout in stub.timeouts.values())


def test_the_policy_endpoint_config_sets_the_load_and_predict_deadlines() -> None:
    config = PolicyEndpointConfig(load_timeout_s=_LOAD_TIMEOUT_S, predict_timeout_s=_PREDICT_TIMEOUT_S)
    (transport,) = set(sidecar_transports(config).values())
    stub = _wire(transport)

    transport.load("gr00t", "pick", {})
    transport.predict("sess-1", Observation(instruction="pick"))

    assert stub.timeouts == {"Load": _LOAD_TIMEOUT_S, "Predict": _PREDICT_TIMEOUT_S}

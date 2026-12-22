"""PolicyServicer.Load: a session is registered only for a caller still waiting on it.

A sync gRPC handler keeps running after its client's deadline passes, so a Load finishing late
would otherwise register a session, and pin its weights, under an id nobody received.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import inference_pb2
import server
from server import PolicyServicer


@pytest.fixture
def loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[PolicyServicer, MagicMock]:
    """A servicer whose Load of ``gr00t``/``pick`` builds a fake wrapper instead of real weights."""
    (tmp_path / "gr00t" / "pick").mkdir(parents=True)
    wrapper = MagicMock()
    monkeypatch.setattr(server, "LeRobotPolicyWrapper", lambda *_args: wrapper)
    return PolicyServicer(MagicMock(checkpoints_mount_dir=str(tmp_path))), wrapper


def _load(servicer: PolicyServicer, *, caller_waiting: bool) -> inference_pb2.LoadReply:
    context = MagicMock()
    context.is_active.return_value = caller_waiting
    return servicer.Load(inference_pb2.LoadRequest(policy_type="gr00t", checkpoint="pick"), context)


def test_load_registers_a_session_for_a_waiting_caller(loaded: tuple[PolicyServicer, MagicMock]) -> None:
    servicer, wrapper = loaded

    reply = _load(servicer, caller_waiting=True)

    assert reply.ok
    assert servicer._sessions == {reply.session_id: wrapper}
    wrapper.close.assert_not_called()


def test_load_finishing_after_the_caller_gave_up_frees_the_policy(loaded: tuple[PolicyServicer, MagicMock]) -> None:
    servicer, wrapper = loaded

    reply = _load(servicer, caller_waiting=False)

    assert not reply.ok
    assert servicer._sessions == {}
    wrapper.close.assert_called_once()


def test_an_abandoned_load_survives_a_close_failure(loaded: tuple[PolicyServicer, MagicMock]) -> None:
    servicer, wrapper = loaded
    wrapper.close.side_effect = RuntimeError("close failed")

    reply = _load(servicer, caller_waiting=False)

    assert not reply.ok
    assert servicer._sessions == {}

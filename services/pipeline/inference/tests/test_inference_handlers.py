from __future__ import annotations

import importlib
import sys
import types

import pytest
from checkpoint_fixture import DATASET_DIGEST, checkpoint_manifest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from loguru import logger
from pipeline_artifacts.manifest import manifest_digest

from policies.checkpoint_manifests import CheckpointIncompatibleError, CheckpointProvenance, Mismatch
from policies.checkpoints import LocalCheckpoint
from services.inference_engine import ResetInterruptedError
from state_machine.engine import EngineState


class _Engine:
    def __init__(self) -> None:
        self.loads: list[tuple[object, ...]] = []
        self.load_error: Exception | None = None
        self.checkpoints: list[LocalCheckpoint] = []
        self.state = EngineState.PAUSED
        self.active_policy = ("gr00t", "pick")
        self.instruction = ""
        self.pause_reason: str | None = None
        self.reset_error: Exception | None = None

    def load_policy(
        self, policy_type: str, checkpoint: str, kwargs: dict[str, str], *, allow_contract_mismatch: bool
    ) -> None:
        self.loads.append((policy_type, checkpoint, allow_contract_mismatch))
        if self.load_error is not None:
            raise self.load_error

    def reset_robot(self) -> None:
        if self.reset_error is not None:
            raise self.reset_error

    def available_checkpoints(self, _policy_type: str) -> list[LocalCheckpoint]:
        return self.checkpoints


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, _Engine]:
    # the real dependencies module builds the ROS node, which needs rclpy's message packages
    monkeypatch.setitem(sys.modules, "dependencies", types.SimpleNamespace(get_engine=None, get_policy_contracts=None))
    monkeypatch.delitem(sys.modules, "handlers.inference", raising=False)
    handlers = importlib.import_module("handlers.inference")
    engine = _Engine()
    monkeypatch.setattr(handlers, "get_engine", lambda: engine)
    app = FastAPI()
    app.include_router(handlers.router)
    return TestClient(app), engine


def test_load_refuses_an_incompatible_checkpoint_with_409_naming_the_fields(api) -> None:
    client, engine = api
    engine.load_error = CheckpointIncompatibleError(
        "gr00t", [Mismatch("policy_interface_digest", "sha256:aa", "sha256:bb", overridable=True)], job_id="job-1"
    )

    response = client.post("/inference/load", json={"type": "gr00t", "checkpoint": "pick"})

    assert response.status_code == 409
    assert "(checkpoint sha256:aa, deployed sha256:bb)" in response.json()["detail"]


def test_an_interface_digest_refusal_tells_the_caller_it_can_be_overridden(api) -> None:
    client, engine = api
    engine.load_error = CheckpointIncompatibleError(
        "gr00t", [Mismatch("policy_interface_digest", "sha256:aa", "sha256:bb", overridable=True)], job_id="job-1"
    )

    body = client.post("/inference/load", json={"type": "gr00t", "checkpoint": "pick"}).json()

    assert body["overridable"] is True
    assert body["mismatches"] == [
        {"field": "policy_interface_digest", "checkpoint": "sha256:aa", "requested": "sha256:bb", "overridable": True}
    ]


def test_a_policy_family_refusal_is_never_overridable(api) -> None:
    client, engine = api
    engine.load_error = CheckpointIncompatibleError(
        "gr00t",
        [
            Mismatch("policy_family", "'pi05'", "'gr00t'", overridable=False),
            Mismatch("policy_interface_digest", "sha256:aa", "sha256:bb", overridable=True),
        ],
        job_id="job-1",
    )

    response = client.post("/inference/load", json={"type": "gr00t", "checkpoint": "pick"})

    assert (response.status_code, response.json()["overridable"]) == (409, False)


def test_load_passes_the_operator_override_to_the_engine(api) -> None:
    client, engine = api

    response = client.post(
        "/inference/load", json={"type": "gr00t", "checkpoint": "pick", "allow_contract_mismatch": True}
    )

    assert response.status_code == 200
    assert engine.loads == [("gr00t", "pick", True)]


def test_load_never_overrides_by_default(api) -> None:
    client, engine = api

    client.post("/inference/load", json={"type": "gr00t", "checkpoint": "pick"})

    assert engine.loads == [("gr00t", "pick", False)]


def test_available_checkpoints_carry_provenance_or_null(api) -> None:
    client, engine = api
    manifest = checkpoint_manifest(step=4000)
    engine.checkpoints = [
        LocalCheckpoint(relative_ref="pick", staged=True, provenance=CheckpointProvenance.of(manifest)),
        LocalCheckpoint(relative_ref="legacy", staged=True),
    ]

    response = client.get("/inference/checkpoints/available", params={"type": "gr00t"})

    published, legacy = response.json()["checkpoints"]
    assert published["provenance"] == {
        "job_id": "job-1",
        "dataset_manifest_digest": DATASET_DIGEST,
        "step": 4000,
        "manifest_digest": manifest_digest(manifest),
    }
    assert legacy["provenance"] is None


def test_status_reports_why_the_engine_paused_itself(api) -> None:
    client, engine = api
    engine.pause_reason = "policy inputs unavailable: stale /cam (0.31 s)"

    assert client.get("/inference/status").json()["pause_reason"] == "policy inputs unavailable: stale /cam (0.31 s)"


def test_status_reports_no_pause_reason_by_default(api) -> None:
    client, _ = api

    assert client.get("/inference/status").json()["pause_reason"] is None


def _errors_logged_by(post) -> list[str]:
    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="ERROR")
    try:
        post()
    finally:
        logger.remove(sink)
    return messages


def test_a_reset_interrupted_by_a_pause_answers_409_without_logging_an_error(api) -> None:
    client, engine = api
    engine.reset_error = ResetInterruptedError("reset-to-home was interrupted; engine PAUSED")
    responses = []

    errors = _errors_logged_by(lambda: responses.append(client.post("/inference/reset")))

    assert responses[0].status_code == 409
    assert "interrupted" in responses[0].json()["detail"]
    assert errors == []


def test_a_failed_reset_answers_409_and_logs_an_error(api) -> None:
    client, engine = api
    engine.reset_error = RuntimeError("reset-to-home failed; engine PAUSED: sync timed out")
    responses = []

    errors = _errors_logged_by(lambda: responses.append(client.post("/inference/reset")))

    assert responses[0].status_code == 409
    assert errors == ["reset failed: reset-to-home failed; engine PAUSED: sync timed out"]

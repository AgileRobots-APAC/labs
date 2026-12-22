from __future__ import annotations

import httpx
import pytest

from training.adapters.inference_holdings import HttpInferenceCheckpoints
from training.application.artifact_report import InferenceHoldings, InferenceUnavailable

PUBLISHED = "sha256:" + "1" * 64
STAGED_S3 = "sha256:" + "2" * 64
UNSTAGED = "sha256:" + "3" * 64


def provenance(digest: str) -> dict[str, object]:
    return {"job_id": "job-1", "dataset_manifest_digest": "sha256:" + "d" * 64, "step": 10, "manifest_digest": digest}


AVAILABLE = {
    "gr00t": [
        {"ref": "local:pick", "relative_ref": "pick", "staged": True, "provenance": provenance(PUBLISHED)},
        {"ref": "local:half", "relative_ref": "half", "staged": False, "provenance": provenance(UNSTAGED)},
        {"ref": "local:hub", "relative_ref": "hub", "staged": True, "provenance": None},
    ],
    "pi05": [
        {
            "ref": "local:s3__bucket__published__place",
            "relative_ref": "s3__bucket__published__place",
            "staged": True,
            "provenance": provenance(STAGED_S3),
        }
    ],
}


def inference(status: dict[str, object], *, failing_path: str | None = None) -> HttpInferenceCheckpoints:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == failing_path:
            return httpx.Response(500, json={"detail": "engine crashed"})
        if request.url.path == "/inference/policies":
            return httpx.Response(200, json={"policies": [{"type": name, "control_rate_hz": 20} for name in AVAILABLE]})
        if request.url.path == "/inference/checkpoints/available":
            policy_type = request.url.params["type"]
            return httpx.Response(200, json={"type": policy_type, "checkpoints": AVAILABLE[policy_type]})
        if request.url.path == "/inference/status":
            return httpx.Response(200, json={"state": "PAUSED", "instruction": ""} | status)
        return httpx.Response(404)

    return HttpInferenceCheckpoints(httpx.Client(base_url="http://inference", transport=httpx.MockTransport(handle)))


def test_staged_checkpoints_are_collected_by_manifest_digest_across_policy_types() -> None:
    holdings = inference({"policy_type": None, "checkpoint": None}).holdings()

    assert holdings == InferenceHoldings(staged=frozenset({PUBLISHED, STAGED_S3}), loaded=None)


@pytest.mark.parametrize(
    "checkpoint", ["s3__bucket__published__place", "s3__bucket__published__place/pretrained_model"]
)
def test_the_loaded_checkpoint_is_the_published_output_holding_it(checkpoint) -> None:
    holdings = inference({"policy_type": "pi05", "checkpoint": checkpoint}).holdings()

    assert holdings.loaded == STAGED_S3


def test_a_loaded_checkpoint_without_a_manifest_names_no_output() -> None:
    assert inference({"policy_type": "gr00t", "checkpoint": "hub"}).holdings().loaded is None


@pytest.mark.parametrize(
    "failing_path", ["/inference/policies", "/inference/checkpoints/available", "/inference/status"]
)
def test_an_inference_error_is_reported_as_unavailable(failing_path) -> None:
    with pytest.raises(InferenceUnavailable, match="500"):
        inference({"policy_type": None, "checkpoint": None}, failing_path=failing_path).holdings()


def test_an_unreachable_inference_service_is_reported_as_unavailable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = HttpInferenceCheckpoints(httpx.Client(base_url="http://inference", transport=httpx.MockTransport(refuse)))

    with pytest.raises(InferenceUnavailable, match="connection refused"):
        client.holdings()

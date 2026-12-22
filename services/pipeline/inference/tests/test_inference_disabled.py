"""``inference.enabled: false`` must keep the engine and its ROS node from ever being built."""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from configs.inference import InferenceConfig, InferenceDisabledError
from handlers.disabled import inference_disabled_response


@pytest.fixture
def dependencies(monkeypatch: pytest.MonkeyPatch):
    # the real ros2.node needs rclpy's message packages; building one here is the failure under test
    def build_node(*_args: object) -> None:
        raise AssertionError("the ROS node was built")

    monkeypatch.setitem(sys.modules, "ros2.node", SimpleNamespace(EngineNode=build_node))
    monkeypatch.delitem(sys.modules, "dependencies", raising=False)
    module = importlib.import_module("dependencies")
    yield module
    sys.modules.pop("dependencies", None)


def test_a_disabled_service_refuses_to_build_the_engine_or_its_node(
    dependencies, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dependencies, "get_config", lambda: InferenceConfig(enabled=False))

    with pytest.raises(InferenceDisabledError):
        dependencies.get_engine_node()
    with pytest.raises(InferenceDisabledError):
        dependencies.get_engine()


def test_a_disabled_engine_is_reported_as_503() -> None:
    app = FastAPI()
    app.add_exception_handler(InferenceDisabledError, inference_disabled_response)

    @app.post("/inference/start")
    def start() -> None:
        raise InferenceDisabledError

    response = TestClient(app).post("/inference/start")

    assert response.status_code == 503
    assert "enabled: false" in response.json()["detail"]

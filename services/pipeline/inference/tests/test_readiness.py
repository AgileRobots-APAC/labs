from __future__ import annotations

import ast
import importlib
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from loguru import logger

from services.readiness import PolicyReadiness, ReadinessChangeFilter, is_ready, topic_readiness

_READY = PolicyReadiness(missing_topics=[], stale_topics=[])


def _stale(*topics_ages: tuple[str, float]) -> PolicyReadiness:
    return PolicyReadiness(missing_topics=[], stale_topics=list(topics_ages))


def test_policy_is_ready_only_without_missing_or_stale_topics() -> None:
    assert _READY.ready
    assert not PolicyReadiness(missing_topics=["/cam"], stale_topics=[]).ready
    assert not _stale(("/cam", 1.5)).ready


def test_serializes_to_the_readyz_policy_shape() -> None:
    readiness = PolicyReadiness(missing_topics=["/joints"], stale_topics=[("/cam", 1.5)])

    assert readiness.as_dict() == {"ready": False, "missing_topics": ["/joints"], "stale_topics": [("/cam", 1.5)]}


def test_topic_readiness_splits_never_seen_from_too_old_topics() -> None:
    last_seen = {"/cam": 10.0, "/joints": 9.0}

    readiness = topic_readiness(last_seen, ["/cam", "/joints", "/wrench"], max_age_s=0.5, now=10.4567)

    assert readiness == PolicyReadiness(missing_topics=["/wrench"], stale_topics=[("/joints", 1.46)])


def test_topic_readiness_counts_a_topic_exactly_at_max_age_as_fresh() -> None:
    assert topic_readiness({"/cam": 9.5}, ["/cam"], max_age_s=0.5, now=10.0).ready


def test_describe_names_missing_then_stale_topics_with_their_age() -> None:
    readiness = PolicyReadiness(missing_topics=["/joints", "/wrench"], stale_topics=[("/cam", 0.31)])

    assert readiness.describe() == "missing /joints, /wrench; stale /cam (0.31 s)"


def test_describe_omits_an_empty_group() -> None:
    assert PolicyReadiness(missing_topics=[], stale_topics=[("/cam", 1.5)]).describe() == "stale /cam (1.5 s)"


def test_is_ready_follows_the_active_policy_only() -> None:
    policies = {"gr00t": _READY, "pi05": _stale(("/cam", 1.5))}

    assert is_ready("gr00t", policies)
    assert not is_ready("pi05", policies)
    assert not is_ready(None, policies)


def test_first_result_counts_as_a_change_even_when_ready() -> None:
    assert ReadinessChangeFilter().changed("gr00t", {"gr00t": _READY})


def test_repeated_not_ready_reason_is_not_a_change() -> None:
    gate = ReadinessChangeFilter()
    gate.changed("gr00t", {"gr00t": _stale(("/cam", 1.0))})

    assert not gate.changed("gr00t", {"gr00t": _stale(("/cam", 1.0))})


def test_stale_age_drift_alone_is_not_a_change() -> None:
    gate = ReadinessChangeFilter()
    gate.changed("gr00t", {"gr00t": _stale(("/cam", 1.0))})

    assert not gate.changed("gr00t", {"gr00t": _stale(("/cam", 7.3))})


def test_a_different_stale_topic_is_a_change() -> None:
    gate = ReadinessChangeFilter()
    gate.changed("gr00t", {"gr00t": _stale(("/cam_left", 1.0))})

    assert gate.changed("gr00t", {"gr00t": _stale(("/cam_right", 1.0))})


def test_a_different_missing_topic_is_a_change() -> None:
    gate = ReadinessChangeFilter()
    gate.changed("gr00t", {"gr00t": PolicyReadiness(missing_topics=["/a"], stale_topics=[])})

    assert gate.changed("gr00t", {"gr00t": PolicyReadiness(missing_topics=["/b"], stale_topics=[])})


def test_switching_the_active_policy_is_a_change() -> None:
    policies = {"gr00t": _stale(("/cam", 1.0)), "pi05": _stale(("/cam", 1.0))}
    gate = ReadinessChangeFilter()
    gate.changed("gr00t", policies)

    assert gate.changed("pi05", policies)


def test_staying_ready_ignores_inactive_policy_changes() -> None:
    gate = ReadinessChangeFilter()
    gate.changed("gr00t", {"gr00t": _READY, "pi05": _stale(("/a", 1.0))})

    assert not gate.changed("gr00t", {"gr00t": _READY, "pi05": _stale(("/b", 1.0))})


def test_becoming_ready_and_back_are_changes() -> None:
    gate = ReadinessChangeFilter()
    gate.changed("gr00t", {"gr00t": _stale(("/cam", 1.0))})

    assert gate.changed("gr00t", {"gr00t": _READY})
    assert gate.changed("gr00t", {"gr00t": _stale(("/cam", 1.0))})


def test_readiness_stays_free_of_framework_and_io_imports() -> None:
    tree = ast.parse((Path(__file__).parents[1] / "src" / "services" / "readiness.py").read_text())
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])

    assert roots & {"fastapi", "loguru", "rclpy", "ros2", "dependencies", "handlers"} == set()


class _Node:
    def __init__(self) -> None:
        self.stale: list[tuple[str, float]] = [("/cam", 1.23)]

    def input_readiness(self, topics: list[str], _max_age_s: float) -> PolicyReadiness:
        return PolicyReadiness(
            missing_topics=[t for t in topics if t == "/joints"],
            stale_topics=[(t, age) for t, age in self.stale if t in topics],
        )


@pytest.fixture
def readyz(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, _Node, list[str]]]:
    # the real dependencies module builds the ROS node, which needs rclpy's message packages
    node = _Node()
    contracts = {"gr00t": SimpleNamespace(input_topics=["/joints", "/cam"]), "pi05": SimpleNamespace(input_topics=[])}
    monkeypatch.setitem(
        sys.modules,
        "dependencies",
        SimpleNamespace(
            get_config=lambda: SimpleNamespace(checks=SimpleNamespace(max_obs_age_s=0.5)),
            get_engine=lambda: SimpleNamespace(active_policy=("gr00t", "pick")),
            get_engine_node=lambda: node,
            get_policy_contracts=lambda: contracts,
        ),
    )
    monkeypatch.delitem(sys.modules, "handlers.health", raising=False)
    app = FastAPI()
    app.include_router(importlib.import_module("handlers.health").router)
    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), filter=lambda r: "/readyz" in r["message"])
    yield TestClient(app), node, messages
    logger.remove(sink)


def test_readyz_reports_every_policy_and_logs_an_unchanged_reason_once(
    readyz: tuple[TestClient, _Node, list[str]],
) -> None:
    client, node, messages = readyz

    first = client.get("/readyz").json()
    node.stale = [("/cam", 9.9)]
    client.get("/readyz")

    assert first == {
        "ready": False,
        "active_policy": "gr00t",
        "policies": {
            "gr00t": {"ready": False, "missing_topics": ["/joints"], "stale_topics": [["/cam", 1.23]]},
            "pi05": {"ready": True, "missing_topics": [], "stale_topics": []},
        },
    }
    assert len(messages) == 1

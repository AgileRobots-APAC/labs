from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from pipeline_configs.policy_contract import PolicyContract, policy_interface_digest

DEPLOYMENT = Path(__file__).parents[5] / "deployments/fr3_duo_example"
CONTRACT_FILES = sorted(DEPLOYMENT.glob("config_contract_*.yml"))

Edit = Callable[[dict[str, Any]], None]


def _raw(path: Path) -> dict[str, Any]:
    raw: dict[str, Any] = yaml.safe_load(path.read_text())
    # round-trip through the model so anchors and defaults are resolved into plain data
    return PolicyContract.model_validate(raw).model_dump(mode="json")


def _digest_after(path: Path, edit: Edit) -> tuple[str, str]:
    raw = _raw(path)
    before = policy_interface_digest(PolicyContract.model_validate(raw))
    edit(raw)
    return before, policy_interface_digest(PolicyContract.model_validate(raw))


def _retopic_everything(raw: dict[str, Any]) -> None:
    for group in ("cameras", "state", "action"):
        for segment in raw[group]:
            segment["topic"] = "/rewired" + segment["topic"]


def _set_camera_resize(raw: dict[str, Any]) -> None:
    for camera in raw["cameras"]:
        camera["resize"] = not camera["resize"]


def _retune_action_buffer(raw: dict[str, Any]) -> None:
    raw["action_buffer"] = {"chunk_size": raw["action_buffer"]["chunk_size"] + 1, "overlap": 0}


def _swap_first_two(group: str) -> Edit:
    def edit(raw: dict[str, Any]) -> None:
        raw[group][0], raw[group][1] = raw[group][1], raw[group][0]

    return edit


def _rename_first(group: str) -> Edit:
    def edit(raw: dict[str, Any]) -> None:
        raw[group][0]["policy_key"] += "_renamed"

    return edit


def _reverse_first_joint_state_elements(group: str) -> Edit:
    def edit(raw: dict[str, Any]) -> None:
        segment = next(item for item in raw[group] if item["message_type"] == "sensor_msgs/JointState")
        segment["element_names"] = list(reversed(segment["element_names"]))

    return edit


def _change_first_camera_shape(raw: dict[str, Any]) -> None:
    height, width, channels = raw["cameras"][0]["shape"]
    raw["cameras"][0]["shape"] = [height // 2, width // 2, channels]


def _switch_first_joint_state_field(raw: dict[str, Any]) -> None:
    segment = next(item for item in raw["state"] if item["message_type"] == "sensor_msgs/JointState")
    segment["field"] = "velocity" if segment["field"] != "velocity" else "position"


def _halve_control_rate(raw: dict[str, Any]) -> None:
    raw["policy"]["control_rate_hz"] /= 2


def _drop_last_action_segment(raw: dict[str, Any]) -> None:
    raw["action"] = raw["action"][:-1]


def test_every_deployment_contract_is_covered() -> None:
    assert {path.name for path in CONTRACT_FILES} >= {
        "config_contract_gr00t.yml",
        "config_contract_molmoact2.yml",
        "config_contract_pi05.yml",
    }


@pytest.mark.parametrize("path", CONTRACT_FILES, ids=lambda path: path.stem)
def test_digest_is_a_prefixed_sha256_and_deterministic(path: Path) -> None:
    contract = PolicyContract.from_yaml(path)

    digest = policy_interface_digest(contract)

    assert re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    assert digest == policy_interface_digest(PolicyContract.from_yaml(path))


@pytest.mark.parametrize("path", CONTRACT_FILES, ids=lambda path: path.stem)
@pytest.mark.parametrize("edit", [_retopic_everything, _set_camera_resize, _retune_action_buffer])
def test_digest_ignores_station_wiring_and_inference_tuning(path: Path, edit: Edit) -> None:
    before, after = _digest_after(path, edit)

    assert before == after


@pytest.mark.parametrize("path", CONTRACT_FILES, ids=lambda path: path.stem)
@pytest.mark.parametrize(
    "edit",
    [
        _swap_first_two("cameras"),
        _swap_first_two("state"),
        _swap_first_two("action"),
        _rename_first("cameras"),
        _rename_first("state"),
        _rename_first("action"),
        _reverse_first_joint_state_elements("state"),
        _reverse_first_joint_state_elements("action"),
        _change_first_camera_shape,
        _switch_first_joint_state_field,
        _drop_last_action_segment,
        _halve_control_rate,
    ],
)
def test_digest_changes_on_feature_order_or_rate_edits(path: Path, edit: Edit) -> None:
    before, after = _digest_after(path, edit)

    assert before != after

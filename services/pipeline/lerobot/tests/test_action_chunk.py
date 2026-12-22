"""action_chunk: predict takes the action tensor whether the policy returns it bare or in a PolicyOutput."""

from __future__ import annotations

import pytest
import torch
from lerobot.lerobot_types import PolicyOutput  # type: ignore[import-untyped]

from policy_wrapper import action_chunk


def test_a_bare_action_tensor_is_returned_as_is() -> None:
    chunk = torch.zeros(1, 16, 7)

    assert action_chunk(chunk) is chunk


def test_a_policy_output_yields_its_action_and_drops_the_prediction() -> None:
    chunk = torch.zeros(1, 16, 7)

    output = PolicyOutput(action=chunk, prediction={"language": {"subtask": ["grasp"]}})

    assert action_chunk(output) is chunk


@pytest.mark.parametrize("output", [{"prediction": {}}, {"action": [0.0, 1.0]}, None, [torch.zeros(1)]])
def test_anything_else_fails_loudly(output: object) -> None:
    with pytest.raises(TypeError, match="predict_action_chunk"):
        action_chunk(output)

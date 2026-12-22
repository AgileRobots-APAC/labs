import json
from typing import Any

import pytest
from pipeline_configs import PolicyContract

from episode_extraction.episode_extractor import DEFAULT_TASK_NAME, EpisodeExtractor, read_task
from episode_extraction.policy_manifest import PolicyManifest


def test_a_contract_without_cameras_is_rejected(editable_contract_data: dict[str, Any]) -> None:
    editable_contract_data["cameras"] = []
    manifest = PolicyManifest.from_contract(PolicyContract.model_validate(editable_contract_data))

    with pytest.raises(ValueError, match="no cameras"):
        EpisodeExtractor(manifest, 20.0)


def test_a_non_rgb_camera_is_rejected(editable_contract_data: dict[str, Any]) -> None:
    editable_contract_data["cameras"][0]["shape"] = [480, 640, 1]
    manifest = PolicyManifest.from_contract(PolicyContract.model_validate(editable_contract_data))

    with pytest.raises(ValueError, match="1 channels"):
        EpisodeExtractor(manifest, 20.0)


def _episode_context(context: dict[str, Any]) -> dict[str, Any]:
    return {"episode_context": {"data": json.dumps(context)}}


def test_the_task_is_the_recorded_task_description() -> None:
    assert read_task(_episode_context({"task_description": "  Pick the cube "})) == "Pick the cube"


@pytest.mark.parametrize(
    "metadata",
    [{}, {"episode_context": {"data": "{not json"}}, _episode_context({"task_description": "  "})],
)
def test_an_episode_without_a_task_description_gets_the_default(metadata: dict[str, Any]) -> None:
    assert read_task(metadata) == DEFAULT_TASK_NAME

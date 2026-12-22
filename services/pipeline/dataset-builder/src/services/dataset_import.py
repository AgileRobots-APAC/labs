"""Cross-checks an operator-picked contract against an imported dataset, whose meta has shapes but no semantics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pipeline_artifacts.dataset_structure import DatasetInventory, dataset_violations
from pipeline_artifacts.manifest import DatasetEpisode
from pipeline_configs import PolicyContract

from lerobot_conversion.lerobot_features import build_modality_config

_VISUAL_DTYPES = frozenset({"video", "image"})
_SPAN_SECTIONS = ("state", "action")


def import_violations(
    contract: PolicyContract,
    inventory: DatasetInventory,
    modality: Mapping[str, Any] | None,
    *,
    codebase_version: str,
) -> list[str]:
    """Every reason `contract` disagrees with the dataset, or the dataset disagrees with itself."""
    if inventory.info is None:
        return ["meta/info.json: missing"]
    violations = _contract_meta_violations(contract, inventory.info)
    if modality is not None:
        violations += _segment_span_violations(contract, modality)
    violations += dataset_violations(inventory, modality or {}, codebase_version=codebase_version)
    return violations


def manifest_episodes(inventory: DatasetInventory) -> tuple[DatasetEpisode, ...]:
    """The manifest's episode list, in the index order the dataset's own meta already sorted them into."""
    return tuple(
        DatasetEpisode(index=episode.index, task=episode.task, length=episode.length) for episode in inventory.episodes
    )


def source_episode_ids(inventory: DatasetInventory) -> tuple[str, ...]:
    """An imported dataset carries no source MCAP UUIDs, so its own LeRobot episode indices stand in."""
    return tuple(str(episode.index) for episode in inventory.episodes)


def _contract_meta_violations(contract: PolicyContract, info: Mapping[str, Any]) -> list[str]:
    features = info.get("features", {})
    violations = _fps_violation(contract, info) + _camera_violations(contract, features)
    violations += _width_violation("state", "observation.state", contract.state_width, features)
    violations += _width_violation("action", "action", contract.action_width, features)
    return violations


def _fps_violation(contract: PolicyContract, info: Mapping[str, Any]) -> list[str]:
    actual = info.get("fps")
    if actual == contract.policy.control_rate_hz:
        return []
    return [f"fps: contract declares {contract.policy.control_rate_hz}, dataset info.json has {actual}"]


def _camera_violations(contract: PolicyContract, features: Mapping[str, Any]) -> list[str]:
    violations: list[str] = []
    for camera in contract.cameras:
        feature = features.get(camera.dataset_feature_name)
        if feature is None:
            violations.append(f"camera {camera.policy_key}: dataset has no feature {camera.dataset_feature_name}")
            continue
        if feature.get("dtype") not in _VISUAL_DTYPES:
            violations.append(
                f"camera {camera.policy_key}: expected a video feature, dataset "
                f"{camera.dataset_feature_name} has dtype {feature.get('dtype')}"
            )
        actual_shape = list(feature.get("shape", []))
        expected_shape = list(camera.shape)
        if actual_shape != expected_shape:
            violations.append(
                f"camera {camera.policy_key}: contract shape {expected_shape}, dataset shape {actual_shape}"
            )
    return violations


def _width_violation(label: str, feature_key: str, expected: int, features: Mapping[str, Any]) -> list[str]:
    actual = (features.get(feature_key, {}).get("shape") or [None])[0]
    if actual == expected:
        return []
    return [f"{label} width: contract {expected}, dataset {feature_key} has {actual}"]


def _segment_span_violations(contract: PolicyContract, modality: Mapping[str, Any]) -> list[str]:
    expected = build_modality_config(contract).to_dict()
    violations = []
    for section in _SPAN_SECTIONS:
        actual, wanted = modality.get(section), expected[section]
        if actual != wanted:
            violations.append(f"{section} segments: contract implies {wanted}, meta/modality.json has {actual}")
    return violations

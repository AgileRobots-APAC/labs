"""Singleton wiring for the inference service (mirrors data-collection)."""

from __future__ import annotations

from functools import lru_cache

from pipeline_configs.policy_contract import PolicyContract, load_policy_contract, policy_contract_filename
from pipeline_configs.station import StationConfig, load_station_config

from configs.inference import InferenceConfig, InferenceDisabledError, load_inference_config
from policies.registry import POLICIES
from ros2.node import EngineNode
from services.inference_engine import InferenceEngine


@lru_cache
def get_config() -> InferenceConfig:
    """Return the cached inference config."""
    return load_inference_config()


@lru_cache
def get_station_config() -> StationConfig:
    """Return the cached station config."""
    return load_station_config()


@lru_cache
def get_policy_contracts() -> dict[str, PolicyContract]:
    """Return every known policy's contract, keyed by policy type.

    Loaded eagerly so a missing or invalid mounted contract fails at startup rather than on the
    first hot-load of that policy family.
    """
    return {policy_type: load_policy_contract(policy_contract_filename(policy_type)) for policy_type in POLICIES}


@lru_cache
def get_engine_node() -> EngineNode:
    """Return the singleton engine ROS 2 node.

    Raises:
        InferenceDisabledError: If the service is disabled; the engine is only reachable through this node.
    """
    if not get_config().enabled:
        raise InferenceDisabledError
    return EngineNode(get_config(), get_station_config(), get_policy_contracts())


@lru_cache
def get_engine() -> InferenceEngine:
    """Return the singleton inference engine."""
    return InferenceEngine(get_config(), get_engine_node(), get_station_config())

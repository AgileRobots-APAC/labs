"""Policy registry: which client each policy type gets, and which sidecar serves it."""

from __future__ import annotations

from unittest.mock import MagicMock

from configs.inference import PolicyEndpointConfig
from policies.lerobot import LeRobotPolicy
from policies.registry import LEROBOT_POLICY_TYPES, POLICIES, sidecar_transports


def test_molmoact2_loads_through_the_lerobot_client() -> None:
    transport = MagicMock()

    policy = POLICIES["molmoact2"]("molmoact2/run/checkpoints/100", {"n_action_steps": "15"}, transport)

    assert isinstance(policy, LeRobotPolicy)
    transport.load.assert_called_once_with("molmoact2", "molmoact2/run/checkpoints/100", {"n_action_steps": "15"})


def test_every_registered_type_is_a_lerobot_type() -> None:
    assert set(POLICIES) == set(LEROBOT_POLICY_TYPES)


def test_every_lerobot_type_shares_the_one_lerobot_sidecar() -> None:
    transports = sidecar_transports(PolicyEndpointConfig())

    assert set(transports) == set(LEROBOT_POLICY_TYPES)
    assert len({id(transport) for transport in transports.values()}) == 1

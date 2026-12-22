"""Model registry — the ``BUILDERS`` pattern from ``dataset-builder``."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from policies.base import Policy
from policies.transport import LocalServerTransport

if TYPE_CHECKING:
    from configs.inference import PolicyEndpointConfig

PolicyLoader = Callable[[str, dict[str, str], LocalServerTransport], Policy]

# Served by the one shared `lerobot` sidecar. A new type also needs its sidecar extra, a
# pipeline_configs _KNOWN_POLICY_TYPES entry and a mounted contract, or startup fails loading contracts
LEROBOT_POLICY_TYPES: tuple[str, ...] = ("gr00t", "pi05", "molmoact2")


def _lerobot_loader(policy_type: str) -> PolicyLoader:
    """Bind a LeRobot-tier loader to its ``policy_type`` (forwarded to the sidecar on Load)."""

    def load(checkpoint: str, kwargs: dict[str, str], transport: LocalServerTransport) -> Policy:
        from policies.lerobot import LeRobotPolicy  # noqa: PLC0415

        return LeRobotPolicy(transport, policy_type, checkpoint, kwargs)

    return load


POLICIES: dict[str, PolicyLoader] = {policy_type: _lerobot_loader(policy_type) for policy_type in LEROBOT_POLICY_TYPES}


def sidecar_transports(endpoints: PolicyEndpointConfig) -> dict[str, LocalServerTransport]:
    """The transport per policy type; every LeRobot type shares one, so a sidecar is unloaded once."""
    transport = LocalServerTransport(
        endpoints.lerobot_endpoint,
        load_timeout_s=endpoints.load_timeout_s,
        predict_timeout_s=endpoints.predict_timeout_s,
    )
    return dict.fromkeys(LEROBOT_POLICY_TYPES, transport)

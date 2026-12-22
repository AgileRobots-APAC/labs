"""Pydantic config for the inference engine, loaded from a mounted YAML."""

from __future__ import annotations

import os

from pydantic import BaseModel, Field
from pydantic_yaml import parse_yaml_file_as


class PolicyEndpointConfig(BaseModel):
    """gRPC endpoints for the always-on model sidecars."""

    lerobot_endpoint: str = "localhost:50252"  # shared by the whole LeRobot tier
    # Must outlast the slowest real load: the sidecar discards one that finishes after the deadline
    load_timeout_s: float = 600.0
    # Bounds a hung sidecar, not the control rate, so it must outlast a policy's slowest (first) inference
    predict_timeout_s: float = 5.0


class ExtraTopicsConfig(BaseModel):
    """Live control topics mirrored alongside the HTTP API."""

    instruction_topic: str = "/inference/task_description"
    default_instruction: str = "Pick up the object"  # initial value only
    pause_topic: str = "/inference/pause"  # Bool: true pauses; false is ignored (resume via HTTP)


class ChecksConfig(BaseModel):
    """Pre-flight and runtime safety timeouts."""

    topic_ready_timeout_s: float = 10.0
    start_sync_timeout_s: float = 10.0
    # Must outlast the coordinator's own 30 s autorecovery timeout, or the wait gives up while
    # recovery is still running and the operation fails on a get_ready the coordinator rejects
    autorecovery_wait_s: float = 35.0
    # Max age of an input topic's latest message, gating load, start, and every control step
    max_obs_age_s: float = 0.2


class ResetConfig(BaseModel):
    """Reset-to-home target: a station-scoped neutral pose per teleop device."""

    # Keyed on config_station teleop_robot ids (must cover them all); each value is that device's
    # follower vector, or ``null`` to leave the device where it is (does not home)
    home: dict[str, list[float] | None]
    sync_timeout_s: float = 15.0  # max wait for the move-to-home SYNCING -> FOLLOWING


class InferenceDisabledError(RuntimeError):
    """Raised when the engine is asked for while ``inference.enabled`` is false."""

    def __init__(self) -> None:
        """Name the config flag, since this message is what the API caller sees."""
        super().__init__("inference is disabled by config (inference.enabled: false)")


class InferenceConfig(BaseModel):
    """Top-level inference-engine configuration."""

    enabled: bool = True
    url: str = "127.0.0.1:3004"  # loopback: the UI server and training call it on this host (main.py splits on ':')
    # In-container checkpoints mount (engine stages <root>/<type>/)
    checkpoints_mount_dir: str = Field(
        default_factory=lambda: os.environ.get("CHECKPOINTS_MOUNT_DIR", "/data/checkpoints")
    )
    policy: PolicyEndpointConfig = Field(default_factory=PolicyEndpointConfig)
    extra_topics: ExtraTopicsConfig = Field(default_factory=ExtraTopicsConfig)
    checks: ChecksConfig = Field(default_factory=ChecksConfig)
    # If None, reset-to-home unavailable (POST /inference/reset 409)
    reset: ResetConfig | None = None

    INFERENCE_CONFIG_PATH: str = "config_inference.yml"

    @classmethod
    def from_yaml(cls, file_path: str = INFERENCE_CONFIG_PATH) -> InferenceConfig:
        """Load inference configuration from a YAML file.

        The mounted file nests everything under an ``inference:`` key.
        """
        return parse_yaml_file_as(_InferenceConfigFile, file_path).inference


class _InferenceConfigFile(BaseModel):
    """Wrapper matching the top-level ``inference:`` key in the YAML file."""

    inference: InferenceConfig


def load_inference_config() -> InferenceConfig:
    """Load inference configuration from the mounted YAML file."""
    return InferenceConfig.from_yaml()

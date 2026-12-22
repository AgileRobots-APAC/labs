"""Deployment facts for the training control plane, loaded from the mounted config_training.yml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from training.application.resources import Shape
from training.domain.models import MAX_GPU_COUNT

TRAINING_CONFIG_PATH = "config_training.yml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _env_path(name: str, default: str | None = None) -> Path:
    value = os.environ.get(name, default)
    if not value:
        raise ValueError(f"{name} is required")
    return Path(value)


class StorageConfig(_Strict):
    # Roots come from the environment because compose also needs them for the same-path mounts (finding 1)
    data_dir: Path = Field(default_factory=lambda: _env_path("TRAINING_DATA_DIR", "/data/training"))
    datasets_root: Path = Field(default_factory=lambda: _env_path("TRAINING_DATASETS_ROOT"))
    artifacts_root: Path = Field(default_factory=lambda: _env_path("TRAINING_ARTIFACTS_ROOT"))

    @field_validator("data_dir", "datasets_root", "artifacts_root")
    @classmethod
    def _normalised_absolute(cls, path: Path) -> Path:
        # Trainer bind mounts reuse these paths on the host, where a relative or `..` path resolves elsewhere
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError(f"{path} must be an absolute, normalised path")
        return path


class RuntimeConfig(_Strict):
    default_seconds: int = Field(default=86400, gt=0)
    maximum_seconds: int = Field(default=172800, gt=0)
    smoke_maximum_seconds: int = Field(default=3600, gt=0)


class LocalBackendConfig(_Strict):
    image: str = "labs-lerobot-train:local"  # the tag `task build` produces
    # Host RAM kept for the station; live local jobs together may use the rest
    host_reserve_gb: int = Field(default=16, ge=0)
    oom_score_adj: int = 500
    # Pins jobs to these physical GPUs; the count must equal the job's gpu_count
    gpu_device_ids: tuple[str, ...] | None = None
    # Broken PCIe P2P hangs the first collective silently, while SHM only costs speed without NVLink
    nccl_p2p_disable: bool = True


class S3StorageConfig(_Strict):
    private_bucket: str
    private_runs_prefix: str = ".training/runs"
    # Write-once job launch documents; apart from runs, which only the job writes
    private_launch_prefix: str = ".training/launch"
    published_bucket: str | None = None  # defaults to private_bucket
    published_prefix: str = "published"
    # s3:<bucket>/<prefix> that scripts/stage-inputs.sh stages into, listed by GET /training/datasets
    datasets: str | None = None


_GpuCount = Annotated[int, Field(ge=1, le=MAX_GPU_COUNT)]

# Fits that GPU count's g6e, g7e, p4d(e) and p5 sizes, or packs onto a larger one, keeping >=5% RAM for ECS
DEFAULT_BATCH_SHAPES = {
    1: Shape(vcpu=16, memory_mib=120000),
    2: Shape(vcpu=23, memory_mib=180000),
    4: Shape(vcpu=46, memory_mib=360000),
    8: Shape(vcpu=92, memory_mib=1100000),
}


class AwsBatchBackendConfig(_Strict):
    job_queue: str
    job_role_arn: str
    storage: S3StorageConfig
    image: str | None = None  # digest-pinned ECR ref from scripts/publish-image.sh
    # Recipe id -> staged s3: base model, used when a request names none; Batch cannot use the local stock copy
    base_models: dict[str, str] = Field(default_factory=dict)
    job_definition_prefix: str = "labs-training"
    # GPU count -> the vCPU and memory a request that leaves them out gets
    shapes: dict[_GpuCount, Shape] = Field(default_factory=lambda: dict(DEFAULT_BATCH_SHAPES))
    retry_attempts: int = 1
    spot: bool = False
    execution_role_arn: str | None = None
    hf_token_secret_arn: str | None = None


class BackendsConfig(_Strict):
    local: LocalBackendConfig = Field(default_factory=LocalBackendConfig)
    aws_batch: AwsBatchBackendConfig | None = None  # absent disables the Batch backend


class TrainingConfig(_Strict):
    url: str = "127.0.0.1:3003"  # loopback: the UI server and CLI call it on this host
    # The station's inference API, asked which published outputs it has staged or loaded; absent leaves that unknown
    inference_url: str | None = None
    aws_region: str | None = None
    poll_interval_seconds: float = Field(default=15, gt=0)
    call_timeout_seconds: float = Field(default=60, gt=0)
    # Publication fails past (checkpoint bytes / this rate) + a fixed slack
    publish_min_mbps: float = Field(default=10, gt=0)
    # Cancels a job queued past this; it detects capacity stalls, so it applies to every backend
    runnable_timeout_seconds: int | None = Field(default=None, gt=0)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    backends: BackendsConfig = Field(default_factory=BackendsConfig)
    # Gates every AWS Batch submission, not just the UI's, since the UI and the CLI share one token
    allow_cloud_submit: bool = False

    @model_validator(mode="after")
    def _default_runtime_within_maximum(self) -> Self:
        if self.runtime.default_seconds > self.runtime.maximum_seconds:
            raise ValueError("runtime.default_seconds must not exceed runtime.maximum_seconds")
        return self

    @property
    def bind(self) -> tuple[str, int]:
        host, _, port = self.url.rpartition(":")
        return host, int(port)

    @classmethod
    def from_yaml(cls, path: str | Path = TRAINING_CONFIG_PATH) -> TrainingConfig:
        document = yaml.safe_load(Path(path).read_text())
        return _TrainingConfigFile.model_validate(document).training


class _TrainingConfigFile(BaseModel):
    # Other top-level blocks belong to other readers, such as the UI
    training: TrainingConfig

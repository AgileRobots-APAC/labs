from __future__ import annotations

import boto3  # type: ignore[import-untyped]

from training.adapters.aws_batch import AwsBatchBackend, AwsBatchConfig, BatchClient, LaunchStore, LogsClient
from training.adapters.local_docker import CliDockerEngine, DockerEngine, LocalDockerBackend, LocalDockerConfig
from training.application.ports import TrainingBackend


def build_backends(
    *,
    local_config: LocalDockerConfig | None = None,
    docker_engine: DockerEngine | None = None,
    batch_config: AwsBatchConfig | None = None,
    batch_client: BatchClient | None = None,
    logs_client: LogsClient | None = None,
    launch_client: LaunchStore | None = None,
) -> dict[str, TrainingBackend]:
    if local_config is None:
        raise ValueError("local Docker config is required")
    local = LocalDockerBackend(docker_engine or CliDockerEngine(), local_config)
    backends: dict[str, TrainingBackend] = {"local": local}
    if batch_config is not None:
        if batch_client is None or logs_client is None or launch_client is None:
            batch_client = boto3.client("batch")
            logs_client = boto3.client("logs")
            launch_client = boto3.client("s3")
        backends["aws_batch"] = AwsBatchBackend(batch_client, logs_client, launch_client, batch_config)
    return backends

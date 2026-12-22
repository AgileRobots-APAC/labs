import pytest

from training.adapters.aws_batch import AwsBatchBackend, AwsBatchConfig
from training.adapters.local_docker import LocalDockerConfig
from training.adapters.registry import build_backends


class FakeDockerEngine:
    pass


class FakeAwsClient:
    pass


def test_local_backend_requires_config_and_is_registered_when_configured(tmp_path) -> None:
    with pytest.raises(ValueError, match="local Docker config"):
        build_backends()

    config = LocalDockerConfig(
        datasets_root=tmp_path / "datasets",
        artifacts_root=tmp_path / "artifacts",
        oom_score_adj=500,
    )
    backends = build_backends(
        local_config=config,
        docker_engine=FakeDockerEngine(),
    )

    assert set(backends) == {"local"}


def test_batch_backend_is_registered_only_when_configured(tmp_path) -> None:
    local = LocalDockerConfig(
        datasets_root=tmp_path / "datasets",
        artifacts_root=tmp_path / "artifacts",
        oom_score_adj=500,
    )
    batch_client = FakeAwsClient()
    logs_client = FakeAwsClient()
    launch_client = FakeAwsClient()
    config = AwsBatchConfig(
        job_queue="labs-training",
        job_definition_prefix="labs-training",
        job_role_arn="arn:aws:iam::123:role/training",
        private_runs_ref="s3:bucket/.training/runs",
        launch_documents_ref="s3:bucket/.training/launch",
    )

    backends = build_backends(
        local_config=local,
        docker_engine=FakeDockerEngine(),
        batch_config=config,
        batch_client=batch_client,
        logs_client=logs_client,
        launch_client=launch_client,
    )

    assert isinstance(backends["aws_batch"], AwsBatchBackend)

import inspect
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from training.adapters.commands import SubprocessCommandRunner
from training.adapters.local_doctor import LocalDoctorHost
from training.application.submission import RuntimeLimits
from training.bootstrap import build_app, require_consistent_backends
from training.config import (
    AwsBatchBackendConfig,
    BackendsConfig,
    S3StorageConfig,
    StorageConfig,
    TrainingConfig,
)
from training.domain.models import RUN_SYNC_INTERVAL_SECONDS
from training.trainer.runtime import run_container_training

S3_SUBMIT_REQUEST = {
    "recipe_id": "gr00t",
    "dataset": "s3:bucket/datasets/v1",
    "output": "s3:bucket/published/run-1",
    "image_digest": "sha256:image",
    "owner": "operator",
}
AUTH = {"Authorization": "Bearer token"}


def _config(tmp_path: Path, *, batch: bool = False, allow_cloud_submit: bool = False) -> TrainingConfig:
    aws_batch = (
        AwsBatchBackendConfig(
            job_queue="queue",
            job_role_arn="arn:aws:iam::123456789012:role/batch-job",
            storage=S3StorageConfig(private_bucket="bucket"),
        )
        if batch
        else None
    )
    return TrainingConfig(
        aws_region="eu-central-1",
        storage=StorageConfig(data_dir=tmp_path, datasets_root=tmp_path, artifacts_root=tmp_path),
        backends=BackendsConfig(aws_batch=aws_batch),
        allow_cloud_submit=allow_cloud_submit,
    )


def _token_file(directory: Path, content: str, mode: int = 0o600) -> Path:
    token_file = directory / "token"
    token_file.write_text(content)
    token_file.chmod(mode)
    return token_file


@pytest.fixture(autouse=True)
def operator_token(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    token_file = _token_file(tmp_path_factory.mktemp("secrets"), "token\n")
    monkeypatch.setenv("TRAINING_OPERATOR_TOKEN_FILE", str(token_file))


def test_training_routes_reject_a_missing_token(tmp_path: Path) -> None:
    client = TestClient(build_app(_config(tmp_path)))

    assert client.get("/training/jobs").status_code == 401
    assert client.get("/training/jobs", headers=AUTH).status_code == 200


def test_the_artifact_report_says_inference_is_unconfigured_without_an_inference_url(tmp_path: Path) -> None:
    client = TestClient(build_app(_config(tmp_path)))

    report = client.get("/training/artifacts", headers=AUTH).json()

    assert report == {
        "outputs": [],
        "inference_unavailable": "no inference service configured (training.inference_url)",
    }


def test_the_artifact_report_asks_the_configured_inference_service(tmp_path: Path) -> None:
    config = _config(tmp_path).model_copy(update={"inference_url": "http://127.0.0.1:1"})
    client = TestClient(build_app(config))

    report = client.get("/training/artifacts", headers=AUTH).json()

    assert report["inference_unavailable"].startswith("inference at http://127.0.0.1:1")


def test_s3_submission_route_reports_backend_unavailable_without_batch_configuration(tmp_path: Path) -> None:
    # No `with`: avoids running the lifespan (and its real ReconciliationLoop/boto3 background polling).
    client = TestClient(build_app(_config(tmp_path)))

    response = client.post("/training/jobs/s3", json=S3_SUBMIT_REQUEST, headers=AUTH)

    assert response.status_code == 503
    assert response.json()["code"] == "backend_unavailable"


def test_s3_submission_is_refused_while_cloud_submit_is_off(tmp_path: Path) -> None:
    client = TestClient(build_app(_config(tmp_path, batch=True)))  # no `with`, as above

    # The unknown recipe would be a 422 if the refusal came after resolving the request
    response = client.post("/training/jobs/s3", json=S3_SUBMIT_REQUEST | {"recipe_id": "does-not-exist"}, headers=AUTH)

    assert response.status_code == 403
    assert response.json()["code"] == "submission_refused"
    assert "training.allow_cloud_submit" in response.json()["detail"]


def test_s3_submission_route_is_live_once_batch_is_configured(tmp_path: Path) -> None:
    client = TestClient(build_app(_config(tmp_path, batch=True, allow_cloud_submit=True)))  # no `with`, as above

    # An unknown recipe fails inside CompactSubmissionResolver before any S3/Batch call, so this proves
    # the route is wired to a real resolver (422 unknown_recipe) rather than stubbed unavailable (503).
    response = client.post("/training/jobs/s3", json=S3_SUBMIT_REQUEST | {"recipe_id": "does-not-exist"}, headers=AUTH)

    assert response.status_code == 422
    assert response.json()["code"] == "unknown_recipe"


def test_an_expired_credential_snapshot_degrades_health_without_blocking_startup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "aws-credentials"))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "token")
    monkeypatch.setenv("AWS_CREDENTIAL_EXPIRATION", "2026-09-23T09:00:00Z")

    with TestClient(build_app(_config(tmp_path, batch=True))) as client:
        report = client.get("/health", headers=AUTH).json()

    assert report["status"] == "degraded"
    assert "still expired" in report["reasons"][0]
    assert (report["credentials"]["source"], report["credentials"]["expires_at"]) == ("static", "2026-09-23T09:00:00Z")


def test_a_station_without_aws_batch_reports_healthy_without_probing_credentials(tmp_path: Path) -> None:
    report = TestClient(build_app(_config(tmp_path))).get("/health", headers=AUTH).json()

    assert (report["status"], report["credentials"]) == ("healthy", None)


@pytest.mark.parametrize("root", ["relative/datasets", "/data/../datasets"])
def test_storage_rejects_a_root_the_trainer_mount_would_resolve_elsewhere(root: str) -> None:
    with pytest.raises(ValidationError, match="absolute, normalised"):
        StorageConfig(data_dir=Path("/data/training"), datasets_root=Path(root), artifacts_root=Path("/data/c"))


def test_storage_roots_default_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRAINING_DATASETS_ROOT", "/srv/datasets/lerobot")
    monkeypatch.setenv("TRAINING_ARTIFACTS_ROOT", "/srv/checkpoints")
    monkeypatch.delenv("TRAINING_DATA_DIR", raising=False)

    storage = StorageConfig()

    assert (storage.data_dir, storage.datasets_root, storage.artifacts_root) == (
        Path("/data/training"),
        Path("/srv/datasets/lerobot"),
        Path("/srv/checkpoints"),
    )


def test_config_file_rejects_unknown_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TRAINING_DATASETS_ROOT", str(tmp_path))
    monkeypatch.setenv("TRAINING_ARTIFACTS_ROOT", str(tmp_path))
    path = tmp_path / "config_training.yml"
    path.write_text("training:\n  poll_interval_secs: 5\n")

    with pytest.raises(ValidationError, match="poll_interval_secs"):
        TrainingConfig.from_yaml(path)


def test_bind_splits_host_and_port() -> None:
    assert TrainingConfig(
        url="127.0.0.1:3004",
        storage=StorageConfig(data_dir=Path("/d"), datasets_root=Path("/d"), artifacts_root=Path("/d")),
    ).bind == ("127.0.0.1", 3004)


def test_backends_advertise_how_often_their_progress_can_change(tmp_path: Path) -> None:
    client = TestClient(build_app(_config(tmp_path, batch=True)))  # no `with`: the reconciler loop is not needed

    refresh = {
        item["name"]: item["progress_refresh_seconds"] for item in client.get("/training/backends", headers=AUTH).json()
    }

    assert refresh == {"local": 5, "aws_batch": RUN_SYNC_INTERVAL_SECONDS}


def test_the_trainer_uploads_run_state_at_the_interval_the_service_advertises() -> None:
    default = inspect.signature(run_container_training).parameters["sync_interval_seconds"].default

    assert default == RUN_SYNC_INTERVAL_SECONDS


def test_backends_advertise_the_resources_each_gpu_count_defaults_to(tmp_path: Path) -> None:
    client = TestClient(build_app(_config(tmp_path, batch=True)))  # no `with`: the reconciler loop is not needed

    resources = {item["name"]: item["resources"] for item in client.get("/training/backends", headers=AUTH).json()}

    assert resources["aws_batch"]["defaults"] == {
        "1": {"vcpu": 16, "memory_mib": 120000},
        "2": {"vcpu": 23, "memory_mib": 180000},
        "4": {"vcpu": 46, "memory_mib": 360000},
        "8": {"vcpu": 92, "memory_mib": 1100000},
    }
    assert resources["aws_batch"]["maximum"] is None
    host_mib = LocalDoctorHost(SubprocessCommandRunner()).host_memory_mib()
    assert host_mib is not None
    assert resources["local"]["maximum"] == {"vcpu": os.cpu_count(), "memory_mib": host_mib - 16 * 1024}
    assert sorted(resources["local"]["defaults"]) == [str(count) for count in range(1, 9)]


CAPPED = RuntimeLimits()
UNCAPPED = RuntimeLimits(caps_full_runs=False)


@pytest.mark.parametrize(
    ("enforcing", "runtimes"),
    [
        ({"local": False, "aws_batch": True}, {"local": UNCAPPED}),
        ({"local": False}, {"local": UNCAPPED, "aws_batch": CAPPED}),
    ],
)
def test_startup_refuses_backends_served_and_described_differently(
    enforcing: dict[str, bool], runtimes: dict[str, RuntimeLimits]
) -> None:
    with pytest.raises(ValueError, match="aws_batch"):
        require_consistent_backends(enforcing, runtimes)


def test_startup_refuses_a_full_run_cap_its_backend_does_not_enforce() -> None:
    with pytest.raises(ValueError, match="cap full runs they do not enforce: \\['local'\\]"):
        require_consistent_backends({"local": False, "aws_batch": True}, {"local": CAPPED, "aws_batch": CAPPED})


def test_startup_accepts_every_served_backend_described_and_every_full_run_cap_enforced() -> None:
    require_consistent_backends({"local": False, "aws_batch": True}, {"aws_batch": CAPPED, "local": UNCAPPED})


def _config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backends: str) -> Path:
    monkeypatch.setenv("TRAINING_DATASETS_ROOT", str(tmp_path))
    monkeypatch.setenv("TRAINING_ARTIFACTS_ROOT", str(tmp_path))
    path = tmp_path / "config_training.yml"
    path.write_text("training:\n  backends:\n" + backends)
    return path


@pytest.mark.parametrize(
    "backend",
    [
        "    local:\n",
        "    aws_batch:\n      job_queue: q\n      job_role_arn: arn:aws:iam::1:role/r\n"
        "      storage:\n        private_bucket: b\n",
    ],
)
def test_no_backend_takes_a_tracking_destination_until_one_is_decided(
    backend: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = backend + "      tracking:\n        space_id: org/x\n"

    with pytest.raises(ValidationError, match="tracking"):
        TrainingConfig.from_yaml(_config_file(tmp_path, monkeypatch, config))

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.aws_setup import (
    SetupValuesError,
    deployment_config,
    main,
    render_policies,
    service_profile,
)
from training.config import TrainingConfig

IAM = Path(__file__).parents[1] / "iam"
VALUES = {
    "AWS_REGION": "eu-central-1",
    "AWS_ACCOUNT_ID": "123456789012",
    "DATASET_BUCKET": "data-bucket",
    "DATASET_PREFIX": "datasets",
    "CHECKPOINT_BUCKET": "ckpt-bucket",
    "BASE_MODEL_BUCKET": "ckpt-bucket",
    "BASE_MODEL_PREFIX": "base-models",
    "TRAINING_S3_PRIVATE_BUCKET": "ckpt-bucket",
    "TRAINING_S3_PRIVATE_RUNS_PREFIX": ".training/runs",
    "TRAINING_S3_PRIVATE_LAUNCH_PREFIX": ".training/launch",
    "TRAINING_S3_PUBLISHED_BUCKET": "published-bucket",
    "TRAINING_S3_PUBLISHED_PREFIX": "published",
    "TRAINING_AWS_BATCH_JOB_QUEUE": "g7e-queue",
    "TRAINING_AWS_BATCH_JOB_DEFINITION_PREFIX": "labs-training",
    "TRAINING_SERVICE_ROLE_NAME": "svc-role",
    "BATCH_JOB_ROLE_NAME": "job-role",
    "BATCH_EXECUTION_ROLE_NAME": "",
    "TRAINING_AWS_BATCH_HF_TOKEN_SECRET_ARN": "",
    "TRAINING_SERVICE_PROFILE": "labs-training-service",
    "TRAINING_SERVICE_SOURCE_PROFILE": "default",
}
WITH_SECRETS = VALUES | {
    "BATCH_EXECUTION_ROLE_NAME": "exec-role",
    "TRAINING_AWS_BATCH_HF_TOKEN_SECRET_ARN": "arn:aws:secretsmanager:eu-central-1:123456789012:secret:hf",
}


def _repository_templates() -> dict[str, str]:
    return {path.name: path.read_text() for path in IAM.glob("*.json")}


def _policy(statements: list[dict]) -> str:
    return json.dumps({"Version": "2012-10-17", "Statement": statements})


def _sids(rendered: str) -> list[str]:
    return [statement["Sid"] for statement in json.loads(rendered)["Statement"]]


def test_fills_placeholders_in_every_nested_string() -> None:
    template = _policy(
        [
            {
                "Sid": "Read",
                "Resource": ["arn:aws:s3:::${DATASET_BUCKET}/${DATASET_PREFIX}/*"],
                "Condition": {"StringLike": {"s3:prefix": ["${DATASET_PREFIX}/*"]}},
            }
        ]
    )

    [statement] = json.loads(render_policies({"p.json": template}, VALUES)["p.json"])["Statement"]

    assert statement["Resource"] == ["arn:aws:s3:::data-bucket/datasets/*"]
    assert statement["Condition"]["StringLike"]["s3:prefix"] == ["datasets/*"]


def test_a_value_with_quotes_stays_valid_json() -> None:
    template = _policy([{"Sid": "S", "Resource": "${DATASET_BUCKET}"}])

    rendered = render_policies({"p.json": template}, VALUES | {"DATASET_BUCKET": 'a"b'})

    assert json.loads(rendered["p.json"])["Statement"][0]["Resource"] == 'a"b'


def test_refuses_every_unset_or_example_value_at_once() -> None:
    template = _policy([{"Sid": "S", "Resource": "${AWS_ACCOUNT_ID}:${DATASET_BUCKET}:${AWS_REGION}"}])
    values = VALUES | {"AWS_ACCOUNT_ID": "<your-account-id>", "DATASET_BUCKET": ""}
    del values["AWS_REGION"]

    with pytest.raises(SetupValuesError) as error:
        render_policies({"p.json": template}, values)

    assert error.value.names == ["AWS_ACCOUNT_ID", "AWS_REGION", "DATASET_BUCKET"]


def test_drops_only_the_statements_whose_optional_value_is_empty() -> None:
    template = _policy(
        [
            {"Sid": "Pull", "Resource": "arn:aws:ecr:${AWS_REGION}"},
            {"Sid": "ReadHf", "Resource": "${TRAINING_AWS_BATCH_HF_TOKEN_SECRET_ARN}"},
        ]
    )

    assert _sids(render_policies({"p.json": template}, VALUES)["p.json"]) == ["Pull"]
    assert _sids(render_policies({"p.json": template}, WITH_SECRETS)["p.json"]) == ["Pull", "ReadHf"]


def test_refuses_a_policy_whose_every_statement_is_left_out() -> None:
    template = _policy([{"Sid": "ReadHf", "Resource": "${TRAINING_AWS_BATCH_HF_TOKEN_SECRET_ARN}"}])

    with pytest.raises(SetupValuesError) as error:
        render_policies({"p.json": template}, VALUES)

    assert error.value.names == ["TRAINING_AWS_BATCH_HF_TOKEN_SECRET_ARN"]
    assert "p.json" in str(error.value)


def test_without_the_execution_role_its_files_and_pass_role_statement_are_left_out() -> None:
    rendered = render_policies(_repository_templates(), VALUES)

    assert not {name for name in rendered if name.startswith("batch-execution-role-")}
    assert "PassOnlyBatchExecutionRole" not in _sids(rendered["training-service-role-policy.json"])
    assert "PassOnlyTrainingJobRole" in _sids(rendered["training-service-role-policy.json"])


def test_with_the_execution_role_every_repository_template_renders_completely() -> None:
    rendered = render_policies(_repository_templates(), WITH_SECRETS)

    assert set(rendered) == set(_repository_templates())
    assert not [name for name, text in rendered.items() if "${" in text]


def test_refuses_a_secret_without_the_execution_role_that_reads_it() -> None:
    values = WITH_SECRETS | {"BATCH_EXECUTION_ROLE_NAME": ""}

    with pytest.raises(SetupValuesError) as error:
        render_policies(_repository_templates(), values)

    assert error.value.names == ["BATCH_EXECUTION_ROLE_NAME"]


@pytest.fixture(autouse=True)
def _storage_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRAINING_DATASETS_ROOT", "/data/datasets/lerobot")
    monkeypatch.setenv("TRAINING_ARTIFACTS_ROOT", "/data/checkpoints")


def _parsed_config(text: str, tmp_path: Path) -> TrainingConfig:
    path = tmp_path / "config_training.yml"
    path.write_text(text)
    return TrainingConfig.from_yaml(path)


def test_the_deployment_config_validates_and_names_the_rendered_resources(tmp_path: Path) -> None:
    config = _parsed_config(deployment_config(VALUES), tmp_path)

    batch = config.backends.aws_batch
    assert config.aws_region == "eu-central-1"
    assert batch.job_queue == "g7e-queue"
    assert batch.job_role_arn == "arn:aws:iam::123456789012:role/job-role"
    assert batch.job_definition_prefix == "labs-training"
    assert batch.execution_role_arn is None
    assert batch.hf_token_secret_arn is None
    assert batch.storage.private_bucket == "ckpt-bucket"
    assert batch.storage.private_launch_prefix == ".training/launch"
    assert batch.storage.published_bucket == "published-bucket"
    assert batch.storage.datasets == "s3:data-bucket/datasets"


def test_the_deployment_config_names_the_execution_role_and_its_secrets_when_set(tmp_path: Path) -> None:
    batch = _parsed_config(deployment_config(WITH_SECRETS), tmp_path).backends.aws_batch

    assert batch.execution_role_arn == "arn:aws:iam::123456789012:role/exec-role"
    assert batch.hf_token_secret_arn == WITH_SECRETS["TRAINING_AWS_BATCH_HF_TOKEN_SECRET_ARN"]


def test_the_deployment_config_refuses_an_unset_value() -> None:
    with pytest.raises(SetupValuesError) as error:
        deployment_config(VALUES | {"TRAINING_AWS_BATCH_JOB_QUEUE": "<your-job-queue-name>"})

    assert error.value.names == ["TRAINING_AWS_BATCH_JOB_QUEUE"]


def test_the_service_profile_assumes_the_service_role_from_the_source_profile() -> None:
    assert service_profile(VALUES).splitlines() == [
        "[profile labs-training-service]",
        "role_arn = arn:aws:iam::123456789012:role/svc-role",
        "source_profile = default",
        "role_session_name = training-control-plane",
    ]


def test_main_replaces_the_rendered_folder_and_prints_what_to_paste(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, value in VALUES.items():
        monkeypatch.setenv(name, value)
    out = tmp_path / "rendered"
    out.mkdir()
    (out / "batch-execution-role-policy.json").write_text("stale")

    assert main(["--iam-dir", str(IAM), "--out-dir", str(out)]) == 0

    assert sorted(path.name for path in out.iterdir()) == sorted(
        name for name in _repository_templates() if not name.startswith("batch-execution-role-")
    )
    printed = capsys.readouterr().out
    assert "job_role_arn: arn:aws:iam::123456789012:role/job-role" in printed
    assert "[profile labs-training-service]" in printed
    assert "TRAINING_SERVICE_PROFILE=labs-training-service" in printed


def test_main_writes_nothing_and_fails_on_an_unset_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, value in VALUES.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("AWS_ACCOUNT_ID")
    out = tmp_path / "rendered"

    assert main(["--iam-dir", str(IAM), "--out-dir", str(out)]) == 1

    assert not out.exists()
    assert "AWS_ACCOUNT_ID" in capsys.readouterr().err

from __future__ import annotations

import json

import pytest
from botocore.exceptions import ClientError
from lerobot_fixture import HYPERPARAMS
from manifest_fixture import CONTRACT_CONTENT
from pipeline_artifacts.manifest import content_digest

from training.adapters.aws_batch import AwsBatchBackend, AwsBatchConfig
from training.application.errors import NotSubmitted, PreflightError
from training.domain.models import JobSpec, JobState
from training.launch_document import LaunchDocument, read_launch_document
from training.recipes.registry import build_recipes


class FakeBatchClient:
    def __init__(self) -> None:
        self.job_definitions: list[dict[str, object]] = []
        self.register_calls: list[dict[str, object]] = []
        self.submit_calls: list[dict[str, object]] = []
        self.describe_jobs_result: dict[str, object] = {"jobs": []}
        self.list_jobs_results: dict[str, dict[str, object]] = {}
        self.terminate_calls: list[dict[str, object]] = []
        self.register_error: Exception | None = None
        self.submit_error: Exception | None = None

    def describe_job_definitions(self, **kwargs: object) -> dict[str, object]:
        return {"jobDefinitions": self.job_definitions}

    def register_job_definition(self, **kwargs: object) -> dict[str, object]:
        if self.register_error is not None:
            raise self.register_error
        self.register_calls.append(kwargs)
        return {"jobDefinitionArn": "arn:job-definition:new:1"}

    def submit_job(self, **kwargs: object) -> dict[str, object]:
        self.submit_calls.append(kwargs)
        if self.submit_error is not None:
            raise self.submit_error
        return {"jobId": "batch-job-id"}

    def describe_jobs(self, **kwargs: object) -> dict[str, object]:
        return self.describe_jobs_result

    def terminate_job(self, **kwargs: object) -> None:
        self.terminate_calls.append(kwargs)

    def list_jobs(self, **kwargs: object) -> dict[str, object]:
        return self.list_jobs_results.get(str(kwargs["jobStatus"]), {"jobSummaryList": []})


class FakeLaunchStore:
    def __init__(self, error: Exception | None = None) -> None:
        self.puts: list[dict[str, object]] = []
        self._error = error

    def put_object(self, **kwargs: object) -> object:
        if self._error is not None:
            raise self._error
        self.puts.append(kwargs)
        return {}


class FakeLogsClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def get_log_events(self, **kwargs: object) -> dict[str, object]:
        self.calls.append(kwargs)
        return {"events": [{"message": "first"}, {"message": "second"}], "nextForwardToken": "next"}


def make_spec(**updates: object) -> JobSpec:
    values: dict[str, object] = {
        "job_id": "job-01k4x4jj6f6n1w40e3y4gg7v9d",
        "recipe_id": "gr00t",
        "backend": "aws_batch",
        "dataset": {"type": "stored", "uri": "s3:bucket/datasets/run", "manifest_digest": "sha256:" + "d" * 64},
        "policy_interface_digest": "sha256:" + "e" * 64,
        "base_checkpoint": {"uri": "s3:bucket/base/model"},
        "output": {"uri": "s3:bucket/published/model"},
        "hyperparams": HYPERPARAMS,
        "contract": {"content": {}, "digest": "sha256:contract"},
        "image_digest": "registry.example/training@sha256:abc",
        "trainer_version": "lerobot==0.7.0",
        "resources": {"gpu_count": 4, "vcpu": 8, "memory_mib": 32768},
        "runtime_timeout_seconds": 7200,
    }
    values.update(updates)
    return JobSpec.model_validate(values)


def make_backend(
    batch: FakeBatchClient | None = None,
    logs: FakeLogsClient | None = None,
    launch: FakeLaunchStore | None = None,
    **config_overrides: object,
) -> AwsBatchBackend:
    return AwsBatchBackend(
        batch or FakeBatchClient(),
        logs or FakeLogsClient(),
        launch or FakeLaunchStore(),
        batch_config(**config_overrides),
    )


def batch_config(**overrides: object) -> AwsBatchConfig:
    config = {
        "job_queue": "labs-training",
        "job_definition_prefix": "labs-training",
        "job_role_arn": "arn:aws:iam::123:role/labs-training-job",
        "retry_attempts": 2,
        "spot": True,
        "private_runs_ref": "s3:bucket/.training/runs",
        "launch_documents_ref": "s3:bucket/.training/launch",
    }
    config.update(overrides)
    return AwsBatchConfig(**config)


def overrides_environment(submission: dict[str, object]) -> dict[str, str]:
    overrides = submission["containerOverrides"]
    assert isinstance(overrides, dict)
    return {item["name"]: item["value"] for item in overrides["environment"]}


def launched_document(launch: FakeLaunchStore, environment: dict[str, str]) -> LaunchDocument:
    [put] = launch.puts
    body = put["Body"]
    assert isinstance(body, bytes)
    return read_launch_document(body, environment["LABS_LAUNCH_SHA256"])


def test_submit_registers_shape_definition_and_passes_runtime_overrides() -> None:
    batch = FakeBatchClient()
    backend = make_backend(batch)
    spec = make_spec()

    handle = backend.submit(spec, ["lerobot-train", "--steps=20"])

    assert handle == "batch-job-id"
    definition = batch.register_calls[0]
    properties = definition["containerProperties"]
    assert properties["image"] == spec.image_digest
    assert properties["jobRoleArn"] == "arn:aws:iam::123:role/labs-training-job"
    assert properties["linuxParameters"] == {"sharedMemorySize": 32768}
    assert properties["mountPoints"] == [{"sourceVolume": "scratch", "containerPath": "/scratch", "readOnly": False}]
    submission = batch.submit_calls[0]
    assert submission["jobName"] == spec.job_id
    assert submission["jobQueue"] == "labs-training"
    assert submission["timeout"] == {"attemptDurationSeconds": 7200}
    assert submission["retryStrategy"]["attempts"] == 2
    assert submission["containerOverrides"]["resourceRequirements"] == [
        {"type": "VCPU", "value": "8"},
        {"type": "MEMORY", "value": "32768"},
        {"type": "GPU", "value": "4"},
    ]
    environment = overrides_environment(submission)
    assert set(environment) == {
        "LABS_LAUNCH_REF",
        "LABS_LAUNCH_SHA256",
        "LABS_DATASET_REF",
        "LABS_BASE_MODEL_REF",
        "LABS_PRIVATE_RUN_REF",
    }
    assert environment["LABS_DATASET_REF"] == "s3:bucket/datasets/run"
    assert environment["LABS_BASE_MODEL_REF"] == "s3:bucket/base/model"
    assert environment["LABS_PRIVATE_RUN_REF"] == f"s3:bucket/.training/runs/{spec.job_id}"


def test_submit_writes_the_launch_document_once_and_passes_only_its_ref_and_digest() -> None:
    batch = FakeBatchClient()
    launch = FakeLaunchStore()
    spec = make_spec()
    argv = ["lerobot-train", "--steps=20"]

    make_backend(batch, launch=launch).submit(spec, argv)

    [put] = launch.puts
    assert (put["Bucket"], put["Key"], put["IfNoneMatch"]) == ("bucket", f".training/launch/{spec.job_id}.json", "*")
    environment = overrides_environment(batch.submit_calls[0])
    assert environment["LABS_LAUNCH_REF"] == f"s3:bucket/.training/launch/{spec.job_id}.json"
    assert launched_document(launch, environment) == LaunchDocument(spec=spec, argv=tuple(argv))
    # The image ENTRYPOINT runs alone; the argv reaches it through the document
    assert "command" not in batch.submit_calls[0]["containerOverrides"]


def test_a_failed_launch_document_write_submits_no_job() -> None:
    batch = FakeBatchClient()

    with pytest.raises(NotSubmitted, match="AccessDenied"):
        make_backend(batch, launch=FakeLaunchStore(PermissionError("AccessDenied"))).submit(
            make_spec(), ["lerobot-train"]
        )

    assert batch.submit_calls == []


def test_a_failed_job_definition_registration_is_not_submitted_and_writes_nothing() -> None:
    batch = FakeBatchClient()
    batch.register_error = ConnectionError("endpoint unreachable")
    launch = FakeLaunchStore()

    with pytest.raises(NotSubmitted, match="endpoint unreachable"):
        make_backend(batch, launch=launch).submit(make_spec(), ["lerobot-train"])

    assert (batch.submit_calls, launch.puts) == ([], [])


def test_a_failed_submit_job_call_stays_ambiguous_because_the_job_may_exist() -> None:
    batch = FakeBatchClient()
    batch.submit_error = TimeoutError("read timed out")

    with pytest.raises(TimeoutError) as raised:
        make_backend(batch).submit(make_spec(), ["lerobot-train"])

    assert not isinstance(raised.value, NotSubmitted)


def _batch_error(code: str, status: int) -> ClientError:
    return ClientError(
        {"Error": {"Code": code, "Message": "refused"}, "ResponseMetadata": {"HTTPStatusCode": status}}, "SubmitJob"
    )


def test_a_submit_job_call_batch_rejects_is_not_submitted() -> None:
    batch = FakeBatchClient()
    batch.submit_error = _batch_error("ClientException", 400)

    with pytest.raises(NotSubmitted, match="ClientException"):
        make_backend(batch).submit(make_spec(), ["lerobot-train"])


def test_a_submit_job_server_error_stays_ambiguous_because_the_job_may_exist() -> None:
    batch = FakeBatchClient()
    batch.submit_error = _batch_error("ServerException", 500)

    with pytest.raises(ClientError) as raised:
        make_backend(batch).submit(make_spec(), ["lerobot-train"])

    assert not isinstance(raised.value, NotSubmitted)


@pytest.mark.parametrize("field", ["private_runs_ref", "launch_documents_ref"])
@pytest.mark.parametrize("ref", ["local:/launch", "s3:bucket", "s3:bucket/", "s3:/prefix"])
def test_config_refuses_a_location_that_is_not_an_s3_prefix(field: str, ref: str) -> None:
    with pytest.raises(ValueError, match=f"{field} must be s3:<bucket>/<prefix>"):
        batch_config(**{field: ref})


def test_launch_documents_land_under_the_configured_prefix_whatever_its_slashes() -> None:
    launch = FakeLaunchStore()
    spec = make_spec()

    make_backend(launch=launch, launch_documents_ref="s3:bucket//.training/launch/").submit(spec, ["lerobot-train"])

    [put] = launch.puts
    assert put["Key"] == f".training/launch/{spec.job_id}.json"


def fr3_duo_gr00t_job(episode_count: int) -> tuple[JobSpec, list[str]]:
    """The fr3_duo_example deployment's contract (3 cameras, 2 arms), rendered by the real gr00t recipe."""
    contract = {"content": CONTRACT_CONTENT, "digest": content_digest(CONTRACT_CONTENT)}
    spec = make_spec(contract=contract, episodes=tuple(range(episode_count)))
    return spec, build_recipes()["gr00t"].render(spec)


@pytest.mark.parametrize("episode_count", [300, 5000])
def test_the_fr3_duo_job_overrides_stay_far_below_the_batch_limit_at_any_episode_count(episode_count: int) -> None:
    batch = FakeBatchClient()
    launch = FakeLaunchStore()
    spec, argv = fr3_duo_gr00t_job(episode_count)

    make_backend(batch, launch=launch).submit(spec, argv)

    # SubmitJob counts the whole containerOverrides JSON against 8192 characters
    assert len(json.dumps(batch.submit_calls[0]["containerOverrides"])) < 1024
    document = launched_document(launch, overrides_environment(batch.submit_calls[0]))
    assert document.argv == tuple(argv)


def test_an_uncapped_spec_is_a_preflight_error_on_batch() -> None:
    with pytest.raises(PreflightError, match="needs runtime_timeout_seconds"):
        make_backend().check_submittable(make_spec(runtime_timeout_seconds=None))


def test_shared_memory_matches_the_jobs_memory_so_one_definition_serves_each_memory_size() -> None:
    batch = FakeBatchClient()
    backend = make_backend(batch)
    small = make_spec(resources={"gpu_count": 1, "vcpu": 16, "memory_mib": 120000})
    large = make_spec(resources={"gpu_count": 8, "vcpu": 92, "memory_mib": 1100000})
    same_memory = make_spec(resources={"gpu_count": 2, "vcpu": 8, "memory_mib": 120000})

    backend.submit(small, ["lerobot-train"])
    backend.submit(large, ["lerobot-train"])

    shm = [call["containerProperties"]["linuxParameters"]["sharedMemorySize"] for call in batch.register_calls]
    assert shm == [120000, 1100000]
    assert backend.job_definition_name(small) == backend.job_definition_name(same_memory)
    assert backend.job_definition_name(small) != backend.job_definition_name(large)


def test_submit_reuses_existing_definition_for_same_fingerprint() -> None:
    batch = FakeBatchClient()
    backend = make_backend(batch)
    expected_name = backend.job_definition_name(make_spec())
    batch.job_definitions = [{"jobDefinitionArn": "arn:existing:7", "jobDefinitionName": expected_name}]

    backend.submit(make_spec(), ["train"])

    assert batch.register_calls == []
    assert batch.submit_calls[0]["jobDefinition"] == "arn:existing:7"


def test_poll_maps_batch_queue_states_without_moving_back_to_pending() -> None:
    batch = FakeBatchClient()
    backend = make_backend(batch)
    batch.describe_jobs_result = {
        "jobs": [{"status": "RUNNABLE", "statusReason": "waiting for capacity", "container": {}}]
    }

    state = backend.poll("batch-job-id")

    assert state.state is JobState.SUBMITTED
    assert state.reason == "RUNNABLE: waiting for capacity"


@pytest.mark.parametrize(
    ("status_reason", "unplaceable"),
    [
        ("MISCONFIGURATION:JOB_RESOURCE_REQUIREMENT - no instance type fits the job", True),
        ("MISCONFIGURATION:COMPUTE_ENVIRONMENT_MAX_RESOURCE - the job exceeds the maximum vCPUs", True),
        ("CAPACITY:INSUFFICIENT_INSTANCE_CAPACITY - waiting for capacity", False),
        ("", False),
    ],
)
def test_poll_flags_a_runnable_job_batch_can_never_place(status_reason: str, unplaceable: bool) -> None:
    batch = FakeBatchClient()
    batch.describe_jobs_result = {"jobs": [{"status": "RUNNABLE", "statusReason": status_reason, "container": {}}]}

    state = make_backend(batch).poll("batch-job-id")

    assert state.state is JobState.SUBMITTED
    assert state.unplaceable is unplaceable


def test_cancel_find_and_logs_use_backend_native_handles() -> None:
    batch = FakeBatchClient()
    logs = FakeLogsClient()
    backend = make_backend(batch, logs)
    batch.list_jobs_results["RUNNING"] = {"jobSummaryList": [{"jobName": make_spec().job_id, "jobId": "batch-job-id"}]}
    batch.describe_jobs_result = {"jobs": [{"status": "RUNNING", "container": {"logStreamName": "stream/name"}}]}

    assert backend.find_by_job_id(make_spec().job_id) == "batch-job-id"
    assert backend.poll("batch-job-id").state is JobState.RUNNING
    page = backend.logs("batch-job-id", "cursor")
    backend.cancel("batch-job-id", "cancelled: exceeded runnable timeout of 300s while queued")

    assert page.lines == ("first", "second")
    assert page.next_cursor == "next"
    assert logs.calls[0]["nextToken"] == "cursor"
    assert batch.terminate_calls == [
        {"jobId": "batch-job-id", "reason": "cancelled: exceeded runnable timeout of 300s while queued"}
    ]


def test_config_rejects_hf_token_secret_without_execution_role() -> None:
    with pytest.raises(ValueError, match="execution_role_arn"):
        batch_config(hf_token_secret_arn="arn:aws:secretsmanager:eu-central-1:123:secret:hf-token")


def test_submit_injects_hf_token_via_secrets_manager_not_plaintext_environment() -> None:
    batch = FakeBatchClient()
    backend = make_backend(
        batch,
        execution_role_arn="arn:aws:iam::123:role/labs-training-batch-exec",
        hf_token_secret_arn="arn:aws:secretsmanager:eu-central-1:123:secret:hf-token",
    )

    backend.submit(make_spec(), ["lerobot-train", "--steps=20"])

    properties = batch.register_calls[0]["containerProperties"]
    assert properties["executionRoleArn"] == "arn:aws:iam::123:role/labs-training-batch-exec"
    assert properties["secrets"] == [
        {"name": "HF_TOKEN", "valueFrom": "arn:aws:secretsmanager:eu-central-1:123:secret:hf-token"}
    ]
    environment_names = {item["name"] for item in batch.submit_calls[0]["containerOverrides"]["environment"]}
    assert "HF_TOKEN" not in environment_names


def test_job_definition_fingerprint_changes_when_hf_token_secret_is_added() -> None:
    without_secret = make_backend().job_definition_name(make_spec())
    with_secret = make_backend(
        execution_role_arn="arn:aws:iam::123:role/labs-training-batch-exec",
        hf_token_secret_arn="arn:aws:secretsmanager:eu-central-1:123:secret:hf-token",
    ).job_definition_name(make_spec())

    assert without_secret != with_secret


def test_find_by_job_id_searches_all_batch_pages() -> None:
    class PaginatedBatchClient(FakeBatchClient):
        def list_jobs(self, **kwargs: object) -> dict[str, object]:
            if kwargs["jobStatus"] != "RUNNING":
                return {"jobSummaryList": []}
            if kwargs.get("nextToken") is None:
                return {
                    "jobSummaryList": [{"jobName": "other-job", "jobId": "other-id"}],
                    "nextToken": "page-2",
                }
            return {"jobSummaryList": [{"jobName": make_spec().job_id, "jobId": "batch-job-id"}]}

    assert make_backend(PaginatedBatchClient()).find_by_job_id(make_spec().job_id) == "batch-job-id"

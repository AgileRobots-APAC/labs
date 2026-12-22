from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Protocol

from botocore.exceptions import ClientError  # type: ignore[import-untyped]
from pipeline_artifacts.refs import parse_ref

from training.application.errors import NotSubmitted, PreflightError
from training.domain.models import BackendJobState, JobSpec, JobState, LogPage
from training.launch_document import LaunchDocument, encode_launch_document

# Batch's blocked-job reasons: a MISCONFIGURATION never clears without an admin, a CAPACITY one can
_UNPLACEABLE_REASON_PREFIX = "MISCONFIGURATION:"


class BatchClient(Protocol):
    def describe_job_definitions(self, **kwargs: object) -> dict[str, Any]: ...

    def register_job_definition(self, **kwargs: object) -> dict[str, Any]: ...

    def submit_job(self, **kwargs: object) -> dict[str, Any]: ...

    def describe_jobs(self, **kwargs: object) -> dict[str, Any]: ...

    def terminate_job(self, **kwargs: object) -> object: ...

    def list_jobs(self, **kwargs: object) -> dict[str, Any]: ...


class LogsClient(Protocol):
    def get_log_events(self, **kwargs: object) -> dict[str, Any]: ...


class LaunchStore(Protocol):
    def put_object(self, **kwargs: object) -> object: ...


@dataclass(frozen=True)
class AwsBatchConfig:
    job_queue: str
    job_definition_prefix: str
    job_role_arn: str
    private_runs_ref: str
    launch_documents_ref: str
    retry_attempts: int = 1
    spot: bool = False
    log_group_name: str = "/aws/batch/job"
    scratch_host_path: str = "/scratch"
    execution_role_arn: str | None = None
    hf_token_secret_arn: str | None = None

    def __post_init__(self) -> None:
        # Refused here so a misconfigured service fails at boot, not after a job record exists
        _s3_prefix("private_runs_ref", self.private_runs_ref)
        _s3_prefix("launch_documents_ref", self.launch_documents_ref)
        if self.hf_token_secret_arn is not None and self.execution_role_arn is None:
            raise ValueError("execution_role_arn is required to inject hf_token_secret_arn")


class AwsBatchBackend:
    name = "aws_batch"
    enforces_runtime_timeout = True
    _QUEUED_STATES = frozenset({"SUBMITTED", "PENDING", "RUNNABLE", "STARTING"})
    _SEARCH_STATES = ("SUBMITTED", "PENDING", "RUNNABLE", "STARTING", "RUNNING")

    def __init__(self, batch: BatchClient, logs: LogsClient, launch: LaunchStore, config: AwsBatchConfig) -> None:
        self._batch = batch
        self._logs = logs
        self._launch = launch
        self._config = config
        self._launch_bucket, self._launch_prefix = _s3_prefix("launch_documents_ref", config.launch_documents_ref)
        self._log_streams: dict[str, str] = {}

    def check_submittable(self, spec: JobSpec) -> None:
        if spec.runtime_timeout_seconds is None:
            raise PreflightError("AWS Batch needs runtime_timeout_seconds")

    def submit(self, spec: JobSpec, argv: list[str]) -> str:
        content, sha256 = encode_launch_document(LaunchDocument(spec=spec, argv=tuple(argv)))
        key = f"{self._launch_prefix}/{spec.job_id}.json"
        container_overrides = self._container_overrides(spec, f"s3:{self._launch_bucket}/{key}", sha256)
        # Any failure here, even a timeout, precedes SubmitJob, so no Batch job can exist
        try:
            job_definition = self._ensure_job_definition(spec)
            # Last before SubmitJob, so only a failed submission can orphan a document; one job id, one submission
            self._launch.put_object(
                Bucket=self._launch_bucket, Key=key, Body=content, ContentType="application/json", IfNoneMatch="*"
            )
        except Exception as error:
            raise NotSubmitted(f"AWS Batch job not submitted: {error}") from error
        retry_strategy: dict[str, object] = {"attempts": self._config.retry_attempts}
        if self._config.spot:
            retry_strategy["evaluateOnExit"] = [
                {"onStatusReason": "Host EC2*", "action": "RETRY"},
                {"onReason": "*", "action": "EXIT"},
            ]
        try:
            response = self._batch.submit_job(
                jobName=spec.job_id,
                jobQueue=self._config.job_queue,
                jobDefinition=job_definition,
                containerOverrides=container_overrides,
                retryStrategy=retry_strategy,
                timeout={"attemptDurationSeconds": spec.runtime_timeout_seconds},
                tags={"labs-job-id": spec.job_id, "labs-recipe-id": spec.recipe_id},
            )
        except ClientError as error:
            # Only a 4xx is a definite rejection; a 5xx, like a timeout, may still have created the job
            if not _is_rejection(error):
                raise
            raise NotSubmitted(f"AWS Batch refused the job: {error}") from error
        return str(response["jobId"])

    def poll(self, handle: str) -> BackendJobState:
        response = self._batch.describe_jobs(jobs=[handle])
        jobs = response.get("jobs", [])
        if not jobs:
            return BackendJobState(state=JobState.UNKNOWN, reason=f"AWS Batch job {handle} was not found")
        job = jobs[0]
        status = str(job["status"])
        container = job.get("container", {})
        if isinstance(container, dict) and container.get("logStreamName"):
            self._log_streams[handle] = str(container["logStreamName"])
        reason = str(job.get("statusReason") or container.get("reason") or "")
        if status in self._QUEUED_STATES:
            detail = f": {reason}" if reason else ""
            return BackendJobState(
                state=JobState.SUBMITTED,
                reason=f"{status}{detail}",
                unplaceable=reason.startswith(_UNPLACEABLE_REASON_PREFIX),
            )
        if status == "RUNNING":
            return BackendJobState(state=JobState.RUNNING, reason=reason or None)
        if status == "SUCCEEDED":
            return BackendJobState(state=JobState.SUCCEEDED)
        if status == "FAILED":
            return BackendJobState(state=JobState.FAILED, reason=reason or "AWS Batch job failed")
        return BackendJobState(state=JobState.UNKNOWN, reason=f"unknown AWS Batch status {status}")

    def cancel(self, handle: str, reason: str) -> None:
        self._batch.terminate_job(jobId=handle, reason=reason)

    def logs(self, handle: str, cursor: str | None) -> LogPage:
        stream = self._log_streams.get(handle)
        if stream is None:
            self.poll(handle)
            stream = self._log_streams.get(handle)
        if stream is None:
            return LogPage(lines=())
        arguments: dict[str, object] = {
            "logGroupName": self._config.log_group_name,
            "logStreamName": stream,
            "startFromHead": True,
        }
        if cursor is not None:
            arguments["nextToken"] = cursor
        response = self._logs.get_log_events(**arguments)
        return LogPage(
            lines=tuple(str(event["message"]) for event in response.get("events", [])),
            next_cursor=response.get("nextForwardToken"),
        )

    def find_by_job_id(self, job_id: str) -> str | None:
        for status in self._SEARCH_STATES:
            next_token: str | None = None
            while True:
                arguments: dict[str, object] = {
                    "jobQueue": self._config.job_queue,
                    "jobStatus": status,
                }
                if next_token is not None:
                    arguments["nextToken"] = next_token
                response = self._batch.list_jobs(**arguments)
                for summary in response.get("jobSummaryList", []):
                    if summary.get("jobName") == job_id:
                        return str(summary["jobId"])
                token = response.get("nextToken")
                if token is None:
                    break
                next_token = str(token)
        return None

    def job_definition_name(self, spec: JobSpec) -> str:
        shape = {
            "image": spec.image_digest,
            "job_role": self._config.job_role_arn,
            "execution_role": self._config.execution_role_arn,
            "hf_token_secret": self._config.hf_token_secret_arn,
            "mounts": [{"container": "/scratch", "host": self._config.scratch_host_path}],
            # /dev/shm is sized to the job's memory, so each memory size gets its own definition
            "shm_size_mib": spec.resources.memory_mib,
        }
        payload = json.dumps(shape, sort_keys=True, separators=(",", ":")).encode()
        return f"{self._config.job_definition_prefix}-{hashlib.sha256(payload).hexdigest()[:12]}"

    def _container_overrides(self, spec: JobSpec, launch_ref: str, launch_sha256: str) -> dict[str, Any]:
        return {
            "environment": [
                {"name": "LABS_LAUNCH_REF", "value": launch_ref},
                {"name": "LABS_LAUNCH_SHA256", "value": launch_sha256},
                {"name": "LABS_DATASET_REF", "value": spec.dataset.uri},
                *(
                    [{"name": "LABS_BASE_MODEL_REF", "value": spec.base_checkpoint.uri}]
                    if spec.base_checkpoint is not None
                    else []
                ),
                {
                    "name": "LABS_PRIVATE_RUN_REF",
                    "value": f"{self._config.private_runs_ref.rstrip('/')}/{spec.job_id}",
                },
            ],
            "resourceRequirements": [
                {"type": "VCPU", "value": str(spec.resources.vcpu)},
                {"type": "MEMORY", "value": str(spec.resources.memory_mib)},
                {"type": "GPU", "value": str(spec.resources.gpu_count)},
            ],
        }

    def _ensure_job_definition(self, spec: JobSpec) -> str:
        name = self.job_definition_name(spec)
        existing = self._batch.describe_job_definitions(jobDefinitionName=name, status="ACTIVE").get(
            "jobDefinitions", []
        )
        if existing:
            return str(existing[-1]["jobDefinitionArn"])
        container_properties: dict[str, Any] = {
            "image": spec.image_digest,
            "jobRoleArn": self._config.job_role_arn,
            "linuxParameters": {"sharedMemorySize": spec.resources.memory_mib},
            "volumes": [{"name": "scratch", "host": {"sourcePath": self._config.scratch_host_path}}],
            "mountPoints": [{"sourceVolume": "scratch", "containerPath": "/scratch", "readOnly": False}],
            "resourceRequirements": [
                {"type": "VCPU", "value": "1"},
                {"type": "MEMORY", "value": "1024"},
            ],
        }
        if self._config.execution_role_arn is not None:
            container_properties["executionRoleArn"] = self._config.execution_role_arn
        secrets: list[dict[str, str]] = []
        if self._config.hf_token_secret_arn is not None:
            secrets.append({"name": "HF_TOKEN", "valueFrom": self._config.hf_token_secret_arn})
        if secrets:
            # Injected via Secrets Manager, not containerOverrides.environment, so it never appears
            # in plaintext in DescribeJobs/CloudTrail
            container_properties["secrets"] = secrets
        response = self._batch.register_job_definition(
            jobDefinitionName=name,
            type="container",
            platformCapabilities=["EC2"],
            containerProperties=container_properties,
        )
        return str(response["jobDefinitionArn"])


def _is_rejection(error: ClientError) -> bool:
    status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return isinstance(status, int) and status in HTTPStatus and HTTPStatus(status).is_client_error


def _s3_prefix(field: str, ref: str) -> tuple[str, str]:
    location = parse_ref(ref)
    bucket, _, prefix = location.value.partition("/")
    if location.scheme != "s3" or not bucket or not prefix.strip("/"):
        raise ValueError(f"{field} must be s3:<bucket>/<prefix>, got {ref!r}")
    return bucket, prefix.strip("/")

from __future__ import annotations

import os
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import boto3  # type: ignore[import-untyped]
import botocore.session  # type: ignore[import-untyped]
import httpx
import uvicorn
from botocore.config import Config  # type: ignore[import-untyped]
from fastapi import FastAPI

from training.adapters.artifact_routing import RoutedArtifactStore
from training.adapters.aws_batch import AwsBatchConfig
from training.adapters.aws_credentials import CachedCredentialProbe, StsCredentialProbe
from training.adapters.commands import SubprocessCommandRunner
from training.adapters.dataset_routing import RoutedDatasetInventory, RoutedDatasetManifests, RoutedDatasetStats
from training.adapters.inference_holdings import HttpInferenceCheckpoints
from training.adapters.json_repository import JsonJobRepository
from training.adapters.local_artifacts import LocalArtifactStore
from training.adapters.local_dataset import (
    LocalDatasetInventory,
    LocalDatasetLister,
    LocalDatasetManifests,
    LocalDatasetStats,
)
from training.adapters.local_docker import CliDockerEngine, LocalDockerConfig, LocalImagePinner
from training.adapters.local_doctor import LocalDoctorHost
from training.adapters.local_models import EmbodimentTagCheck, LocalBaseCheckpointCheck, LocalStockModelStager
from training.adapters.observer import LoggingReconciliationObserver
from training.adapters.operator_token import load_operator_token
from training.adapters.presets import load_presets
from training.adapters.publication_workers import ThreadedPublications
from training.adapters.registry import build_backends
from training.adapters.runtime import new_job_id, utc_now
from training.adapters.s3_artifacts import S3ArtifactConfig, S3ArtifactStore
from training.adapters.s3_dataset import S3DatasetInventory, S3DatasetLister, S3DatasetManifests, S3DatasetStats
from training.adapters.scheduler import ReconciliationLoop
from training.adapters.timeout import ThreadTimeoutRunner
from training.api.app import create_app
from training.application.artifact_report import ArtifactReporter
from training.application.catalog import BackendInfo, DatasetLister, TrainingCatalog
from training.application.compact_submission import BackendDefaults, CompactSubmissionResolver
from training.application.dataset_integrity import DatasetStructureCheck
from training.application.doctor import LocalDoctor
from training.application.health import ServiceHealth
from training.application.orchestrator import Orchestrator
from training.application.ports import ArtifactStore, TrainingBackend
from training.application.preflight import Preflight
from training.application.publication import PublicationLimits, Publisher
from training.application.reconciler import Reconciler
from training.application.resources import ResourceLimits, host_limits
from training.application.submission import RuntimeLimits, SubmissionPlanner
from training.config import LocalBackendConfig, TrainingConfig
from training.domain.models import MAX_GPU_COUNT, RUN_SYNC_INTERVAL_SECONDS
from training.recipes.registry import build_recipes

_PUBLISH_DEADLINE_SLACK_SECONDS = 300
_STALE_AFTER_POLL_INTERVALS = 10
# The report waits on every inference call, so a hung engine must not hold the request
_INFERENCE_TIMEOUT_SECONDS = 5
# Local trainers append progress as they log; this only bounds how often the UI asks
_LOCAL_PROGRESS_REFRESH_SECONDS = 5
# The image copies examples/ beside src/, as the checkout has it
_PRESETS_DIR = Path(__file__).resolve().parents[2] / "examples"
_GPU_COUNTS = tuple(range(1, MAX_GPU_COUNT + 1))
_CLOUD_SUBMIT_OFF = "set training.allow_cloud_submit in config_training.yml"


def build_app(config: TrainingConfig | None = None) -> FastAPI:
    config = config or TrainingConfig.from_yaml()
    data_dir = config.storage.data_dir
    artifacts_root = config.storage.artifacts_root
    repository = JsonJobRepository(data_dir / "jobs")
    recipes = build_recipes()
    local = config.backends.local
    local_config = LocalDockerConfig(
        datasets_root=config.storage.datasets_root,
        artifacts_root=artifacts_root,
        oom_score_adj=local.oom_score_adj,
        gpu_device_ids=local.gpu_device_ids,
        forward_hf_token=bool(os.getenv("HF_TOKEN")),
        disable_nccl_p2p=local.nccl_p2p_disable,
    )
    batch = config.backends.aws_batch
    operator_token = load_operator_token(os.environ, required=True)
    call_timeouts = Config(connect_timeout=config.call_timeout_seconds, read_timeout=config.call_timeout_seconds)
    # One session, so the credential probe sees exactly the credentials every client refreshes
    aws_core = botocore.session.Session()
    aws = boto3.Session(botocore_session=aws_core, region_name=config.aws_region)
    # Also inspects s3: datasets of local jobs, so it exists without Batch
    s3_client = aws.client("s3", config=call_timeouts)
    batch_config = None
    batch_client = None
    s3_artifacts = None
    s3_submissions = None
    runtime = RuntimeLimits(
        default_seconds=config.runtime.default_seconds,
        maximum_seconds=config.runtime.maximum_seconds,
        smoke_maximum_seconds=config.runtime.smoke_maximum_seconds,
    )
    local_defaults = BackendDefaults(output_root="local:", image=local.image)
    doctor_host = LocalDoctorHost(SubprocessCommandRunner(), local.gpu_device_ids)
    backend_infos = [
        _backend_info(
            "local",
            local_defaults,
            replace(runtime, caps_full_runs=False),
            _LOCAL_PROGRESS_REFRESH_SECONDS,
            _local_resource_limits(local, doctor_host.host_memory_mib()),
        )
    ]
    dataset_sources: list[DatasetLister] = [LocalDatasetLister(config.storage.datasets_root)]
    smoke_output_roots = {"local": f"{local_defaults.output_root}smoke"}
    if batch is not None:
        storage = batch.storage
        published_bucket = storage.published_bucket or storage.private_bucket
        batch_config = AwsBatchConfig(
            job_queue=batch.job_queue,
            job_definition_prefix=batch.job_definition_prefix,
            job_role_arn=batch.job_role_arn,
            private_runs_ref=f"s3:{storage.private_bucket}/{storage.private_runs_prefix.strip('/')}",
            launch_documents_ref=f"s3:{storage.private_bucket}/{storage.private_launch_prefix.strip('/')}",
            retry_attempts=batch.retry_attempts,
            spot=batch.spot,
            execution_role_arn=batch.execution_role_arn,
            hf_token_secret_arn=batch.hf_token_secret_arn,
        )
        batch_client = aws.client("batch")
        batch_defaults = BackendDefaults(
            output_root=f"s3:{published_bucket}/{storage.published_prefix.strip('/')}/",
            image=batch.image,
            base_checkpoints=batch.base_models,
        )
        backend_infos.append(
            _backend_info(
                "aws_batch",
                batch_defaults,
                runtime,
                RUN_SYNC_INTERVAL_SECONDS,
                ResourceLimits(defaults=batch.shapes),
                queue=batch.job_queue,
            )
        )
        smoke_output_roots["s3"] = f"{batch_defaults.output_root}smoke"
        if storage.datasets is not None:
            dataset_sources.append(S3DatasetLister(s3_client, storage.datasets))
        s3_artifacts = S3ArtifactStore(
            s3_client,
            S3ArtifactConfig(
                private_bucket=storage.private_bucket,
                private_runs_prefix=storage.private_runs_prefix,
                published_bucket=published_bucket,
                published_prefix=storage.published_prefix,
            ),
        )
        s3_submissions = CompactSubmissionResolver("aws_batch", recipes, S3DatasetStats(s3_client), batch_defaults)
    backends = build_backends(
        local_config=local_config,
        docker_engine=CliDockerEngine(config.call_timeout_seconds),
        batch_config=batch_config,
        batch_client=batch_client,
        logs_client=aws.client("logs") if batch_config is not None else None,
        launch_client=s3_client,
    )
    datasets = RoutedDatasetInventory(
        {"local": LocalDatasetInventory(local_config.datasets_root), "s3": S3DatasetInventory(s3_client)}
    )
    local_artifacts = LocalArtifactStore(artifacts_root)
    artifacts: dict[str, ArtifactStore] = {
        "local": RoutedArtifactStore(
            local_artifacts,
            {"local": local_artifacts, **({"s3": s3_artifacts} if s3_artifacts is not None else {})},
        ),
        **({"aws_batch": s3_artifacts} if s3_artifacts is not None else {}),
    }
    preflight = Preflight(
        environmental_checks=(
            DatasetStructureCheck(datasets),
            LocalBaseCheckpointCheck(artifacts_root),
            EmbodimentTagCheck(artifacts_root),
        )
    )
    orchestrator = Orchestrator(
        repository,
        recipes,
        backends,
        preflight,
        os.getenv("SERVICE_SHA", "dev"),
        new_job_id,
        utc_now,
        _submission_planner(
            backends,
            backend_infos,
            datasets,
            smoke_output_roots,
            RoutedDatasetManifests(
                {"local": LocalDatasetManifests(local_config.datasets_root), "s3": S3DatasetManifests(s3_client)}
            ),
        ),
        artifacts=artifacts,
        submission_refusals={} if config.allow_cloud_submit else {"aws_batch": _CLOUD_SUBMIT_OFF},
        admission=threading.Lock(),
    )
    publisher = Publisher(
        repository,
        artifacts,
        utc_now,
        time.monotonic,
        PublicationLimits(
            min_bytes_per_second=config.publish_min_mbps * 1e6,
            slack_seconds=_PUBLISH_DEADLINE_SLACK_SECONDS,
        ),
    )
    reconciler = Reconciler(
        repository,
        backends,
        ThreadTimeoutRunner(config.call_timeout_seconds),
        LoggingReconciliationObserver(),
        utc_now,
        ThreadedPublications(publisher.publish),
        runnable_timeout_seconds=config.runnable_timeout_seconds,
        artifacts=artifacts,
    )
    lifecycle = ReconciliationLoop(reconciler, config.poll_interval_seconds)
    # Local-only stations reach AWS only for s3: datasets, so a missing identity must not degrade them
    credentials = (
        CachedCredentialProbe(
            StsCredentialProbe(aws_core, aws.client("sts", config=call_timeouts), utc_now), time.monotonic
        )
        if batch is not None
        else None
    )
    stale_after = timedelta(seconds=_STALE_AFTER_POLL_INTERVALS * config.poll_interval_seconds)
    health = ServiceHealth(repository, credentials, utc_now, stale_after)
    local_submissions = CompactSubmissionResolver(
        "local",
        recipes,
        # The local backend stages s3: datasets, so their stats must be read where they live
        RoutedDatasetStats({"local": LocalDatasetStats(local_config.datasets_root), "s3": S3DatasetStats(s3_client)}),
        local_defaults,
    )
    station = LocalDoctor(doctor_host, str(config.storage.datasets_root), str(artifacts_root), local.host_reserve_gb)
    catalog = TrainingCatalog(backend_infos, load_presets(_PRESETS_DIR), dataset_sources, station.run)
    return create_app(
        orchestrator,
        lifecycle,
        recipes,
        catalog,
        model_stager=LocalStockModelStager(artifacts_root, recipes),
        local_submissions=local_submissions,
        health=health,
        artifact_report=ArtifactReporter(repository, _inference_checkpoints(config.inference_url)),
        s3_submissions=s3_submissions,
        operator_token=operator_token,
    )


# An undescribed backend would plan with built-in limits; the reconciler enforces only smoke caps
def require_consistent_backends(enforces_timeout: Mapping[str, bool], runtimes: Mapping[str, RuntimeLimits]) -> None:
    differing = set(enforces_timeout) ^ set(runtimes)
    if differing:
        raise ValueError(f"backends served and described differ: {sorted(differing)}")
    unenforced = sorted(
        name for name, enforces in enforces_timeout.items() if runtimes[name].caps_full_runs and not enforces
    )
    if unenforced:
        raise ValueError(f"backends cap full runs they do not enforce: {unenforced}")


def _submission_planner(
    backends: Mapping[str, TrainingBackend],
    backend_infos: Sequence[BackendInfo],
    datasets: RoutedDatasetInventory,
    smoke_output_roots: Mapping[str, str],
    manifests: RoutedDatasetManifests,
) -> SubmissionPlanner:
    runtimes = {info.name: info.runtime for info in backend_infos}
    enforces_timeout = {name: backend.enforces_runtime_timeout for name, backend in backends.items()}
    require_consistent_backends(enforces_timeout, runtimes)
    return SubmissionPlanner(
        runtimes,
        datasets,
        smoke_output_roots,
        image_pinners={"local": LocalImagePinner(SubprocessCommandRunner())},
        manifests=manifests,
        resource_limits={info.name: info.resources for info in backend_infos},
    )


def _inference_checkpoints(url: str | None) -> HttpInferenceCheckpoints | None:
    if url is None:
        return None
    return HttpInferenceCheckpoints(httpx.Client(base_url=url, timeout=_INFERENCE_TIMEOUT_SECONDS))


def _local_resource_limits(local: LocalBackendConfig, host_memory_mib: int | None) -> ResourceLimits:
    return host_limits(
        memory_mib=host_memory_mib,
        vcpu=os.cpu_count() or 1,
        reserve_mib=local.host_reserve_gb * 1024,
        gpu_counts=(len(local.gpu_device_ids),) if local.gpu_device_ids is not None else _GPU_COUNTS,
    )


def _backend_info(
    name: str,
    defaults: BackendDefaults,
    runtime: RuntimeLimits,
    refresh_seconds: float,
    resources: ResourceLimits,
    queue: str | None = None,
) -> BackendInfo:
    return BackendInfo(
        name=name,
        image=defaults.image,
        output_root=defaults.output_root,
        runtime=runtime,
        progress_refresh_seconds=refresh_seconds,
        resources=resources,
        queue=queue,
    )


def serve() -> None:
    config = TrainingConfig.from_yaml()
    host, port = config.bind
    # One worker: the JSON job store is process-safe only within one process
    uvicorn.run(build_app(config), host=host, port=port, workers=1)

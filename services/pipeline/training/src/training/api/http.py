from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel

from training.api.errors import ErrorResponse
from training.application.artifact_report import ArtifactReport, ArtifactReporter
from training.application.catalog import BackendInfo, DatasetCatalog, Preset, TrainingCatalog
from training.application.compact_submission import CompactSubmissionResolver
from training.application.doctor import DoctorReport
from training.application.errors import BackendUnavailable
from training.application.health import ServiceHealth
from training.application.orchestrator import DryRunResult, JobFilter, Orchestrator
from training.application.ports import Recipe, StockModelStager
from training.application.submission import SubmitJob
from training.domain.models import (
    STORED_RECORD_CONTEXT,
    CompactSubmitJob,
    JobRecord,
    JobState,
    LogPage,
    ProgressEvent,
    StockModelStatus,
)


class RecipeInfo(BaseModel):
    recipe_id: str
    supported_backends: list[str]
    defaults: dict[str, Any]
    hyperparameters: dict[str, Any]  # JSON Schema carrying each field's validation bounds
    smoke_hyperparams: dict[str, Any]  # What a smoke run overrides, so a client can tell capped values from chosen ones


class JobListing(JobRecord):
    # Derived per request from updated_at, never persisted
    stale: bool


def create_router(
    orchestrator: Orchestrator,
    recipes: Mapping[str, Recipe],
    catalog: TrainingCatalog,
    model_stager: StockModelStager,
    local_submissions: CompactSubmissionResolver,
    health: ServiceHealth,
    artifact_report: ArtifactReporter,
    s3_submissions: CompactSubmissionResolver | None = None,
    auth_dependency: Callable[..., Any] | None = None,
) -> APIRouter:
    dependencies = [Depends(auth_dependency)] if auth_dependency is not None else []
    router = APIRouter(
        prefix="/training",
        dependencies=dependencies,
        responses={
            status.HTTP_422_UNPROCESSABLE_CONTENT: {
                "model": ErrorResponse,
                "description": "Request or capability validation failed",
            }
        },
    )

    @router.post(
        "/jobs",
        response_model=JobRecord,
        status_code=status.HTTP_201_CREATED,
        responses={status.HTTP_403_FORBIDDEN: {"model": ErrorResponse}},
    )
    def submit(command: SubmitJob) -> JobRecord:
        return orchestrator.submit(command)

    @router.post("/jobs/local", response_model=JobRecord, status_code=status.HTTP_201_CREATED)
    def submit_local(command: CompactSubmitJob) -> JobRecord:
        return orchestrator.submit_compact(local_submissions, command)

    @router.post("/jobs/local/dry-run", response_model=DryRunResult)
    def dry_run_local(command: CompactSubmitJob) -> DryRunResult:
        return orchestrator.dry_run(local_submissions.resolve(command))

    @router.post(
        "/jobs/s3",
        response_model=JobRecord,
        status_code=status.HTTP_201_CREATED,
        responses={
            status.HTTP_403_FORBIDDEN: {"model": ErrorResponse},
            status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
        },
    )
    def submit_s3(command: CompactSubmitJob) -> JobRecord:
        if s3_submissions is None:
            raise BackendUnavailable("aws_batch")
        return orchestrator.submit_compact(s3_submissions, command)

    @router.post(
        "/jobs/s3/dry-run",
        response_model=DryRunResult,
        responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
    )
    def dry_run_s3(command: CompactSubmitJob) -> DryRunResult:
        if s3_submissions is None:
            raise BackendUnavailable("aws_batch")
        return orchestrator.dry_run(s3_submissions.resolve(command))

    @router.get("/jobs", response_model=list[JobListing])
    def list_jobs(
        state: JobState | None = None,
        recipe: str | None = None,
        backend: str | None = None,
    ) -> list[JobListing]:
        return [
            JobListing.model_validate(
                record.model_dump() | {"stale": health.is_stale(record)}, context=STORED_RECORD_CONTEXT
            )
            for record in orchestrator.list_jobs(JobFilter(state=state, recipe=recipe, backend=backend))
        ]

    @router.get(
        "/jobs/{job_id}",
        response_model=JobRecord,
        responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
    )
    def get_job(job_id: str) -> JobRecord:
        return orchestrator.get(job_id)

    @router.get(
        "/jobs/{job_id}/logs",
        response_model=LogPage,
        responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
    )
    def logs(job_id: str, cursor: str | None = None) -> LogPage:
        return orchestrator.logs(job_id, cursor)

    @router.get(
        "/jobs/{job_id}/progress",
        response_model=list[ProgressEvent],
        responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
    )
    def progress(
        job_id: str,
        after: int = Query(default=0, ge=0, description="events the caller already holds; progress is append-only"),
    ) -> list[ProgressEvent]:
        return orchestrator.progress(job_id)[after:]

    @router.post(
        "/jobs/{job_id}/cancel",
        response_model=JobRecord,
        responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
    )
    def cancel(job_id: str) -> JobRecord:
        return orchestrator.cancel(job_id)

    @router.post(
        "/jobs/{job_id}/publish",
        response_model=JobRecord,
        responses={
            status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
            status.HTTP_409_CONFLICT: {"model": ErrorResponse},
        },
    )
    def publish(job_id: str) -> JobRecord:
        return orchestrator.retry_publication(job_id)

    @router.get("/recipes", response_model=list[RecipeInfo])
    def list_recipes() -> list[RecipeInfo]:
        return [
            RecipeInfo(
                recipe_id=item.recipe_id,
                supported_backends=sorted(item.supported_backends),
                defaults=item.default_hyperparams,
                hyperparameters=item.hyperparameter_model.model_json_schema(),
                smoke_hyperparams=dict(item.smoke_hyperparams),
            )
            for item in recipes.values()
        ]

    @router.get("/backends", response_model=tuple[BackendInfo, ...])
    def list_backends() -> tuple[BackendInfo, ...]:
        return catalog.backends()

    @router.get("/presets", response_model=tuple[Preset, ...])
    def list_presets() -> tuple[Preset, ...]:
        return catalog.presets()

    @router.get("/datasets", response_model=DatasetCatalog)
    def list_datasets() -> DatasetCatalog:
        return catalog.datasets()

    # Runs in the service because the station check needs the service's view of Docker and the GPUs
    @router.get("/station", response_model=DoctorReport)
    def station() -> DoctorReport:
        return catalog.station()

    @router.get("/artifacts", response_model=ArtifactReport)
    def artifacts() -> ArtifactReport:
        return artifact_report.report()

    @router.get("/models", response_model=list[StockModelStatus])
    def list_models() -> list[StockModelStatus]:
        return model_stager.list()

    @router.get("/models/{recipe_id}", response_model=StockModelStatus)
    def model_status(recipe_id: str) -> StockModelStatus:
        return model_stager.status(recipe_id)

    @router.post("/models/{recipe_id}/stage", response_model=StockModelStatus, status_code=status.HTTP_202_ACCEPTED)
    def stage_model(recipe_id: str) -> StockModelStatus:
        return model_stager.stage(recipe_id)

    return router

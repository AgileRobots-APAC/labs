from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Protocol

from fastapi import Depends, FastAPI

from training.api.auth import operator_auth
from training.api.errors import install_error_handlers
from training.api.http import create_router
from training.application.artifact_report import ArtifactReporter
from training.application.catalog import TrainingCatalog
from training.application.compact_submission import CompactSubmissionResolver
from training.application.health import HealthReport, ServiceHealth
from training.application.orchestrator import Orchestrator
from training.application.ports import Recipe, StockModelStager


class Lifecycle(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...


def create_app(
    orchestrator: Orchestrator,
    lifecycle: Lifecycle,
    recipes: Mapping[str, Recipe],
    catalog: TrainingCatalog,
    model_stager: StockModelStager,
    local_submissions: CompactSubmissionResolver,
    health: ServiceHealth,
    artifact_report: ArtifactReporter,
    s3_submissions: CompactSubmissionResolver | None = None,
    operator_token: str | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        lifecycle.start()
        try:
            yield
        finally:
            lifecycle.stop()

    app = FastAPI(title="Training", version="0.1.0", lifespan=lifespan)
    install_error_handlers(app)
    auth_dependency = operator_auth(operator_token)
    app.include_router(
        create_router(
            orchestrator,
            recipes,
            catalog,
            model_stager,
            local_submissions,
            health,
            artifact_report,
            s3_submissions,
            auth_dependency=auth_dependency,
        )
    )

    @app.get("/")
    def root() -> dict[str, str]:
        return {"service": "Training", "version": "0.1.0", "status": "operational"}

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "healthy"}

    # behind the token, unlike /healthz, because errors and job ids name account resources
    @app.get(
        "/health",
        response_model=HealthReport,
        dependencies=[Depends(auth_dependency)] if auth_dependency is not None else [],
    )
    def health_report() -> HealthReport:
        return health.report()

    return app

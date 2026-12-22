from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from training.application.errors import (
    BackendUnavailable,
    InvalidJobSpec,
    InvalidPublicationState,
    JobNotFound,
    NotSubmitted,
    OutputTaken,
    PreflightError,
    StaleJobRecord,
    StockModelUnavailable,
    SubmissionRefused,
    UnknownBackend,
    UnknownRecipe,
    UnreadableJobRecord,
)


class ErrorResponse(BaseModel):
    code: str
    detail: str | list[dict[str, object]]


def error_response(status_code: int, code: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=ErrorResponse(code=code, detail=detail).model_dump())


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def validation_failed(_request: Request, error: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"code": "validation_error", "detail": jsonable_encoder(error.errors())},
        )

    @app.exception_handler(InvalidJobSpec)
    async def submission_invalid(_request: Request, error: InvalidJobSpec) -> JSONResponse:
        return error_response(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_job_spec", str(error))

    @app.exception_handler(JobNotFound)
    async def job_not_found(_request: Request, error: JobNotFound) -> JSONResponse:
        return error_response(status.HTTP_404_NOT_FOUND, "job_not_found", str(error))

    @app.exception_handler(UnreadableJobRecord)
    async def unreadable_record(_request: Request, error: UnreadableJobRecord) -> JSONResponse:
        return error_response(status.HTTP_500_INTERNAL_SERVER_ERROR, "job_record_unreadable", str(error))

    @app.exception_handler(InvalidPublicationState)
    async def invalid_publication(_request: Request, error: InvalidPublicationState) -> JSONResponse:
        return error_response(status.HTTP_409_CONFLICT, "invalid_publication_state", str(error))

    @app.exception_handler(StaleJobRecord)
    async def stale_record(_request: Request, error: StaleJobRecord) -> JSONResponse:
        return error_response(status.HTTP_409_CONFLICT, "job_changed", str(error))

    @app.exception_handler(OutputTaken)
    async def output_taken(_request: Request, error: OutputTaken) -> JSONResponse:
        return error_response(status.HTTP_409_CONFLICT, "output_taken", str(error))

    @app.exception_handler(UnknownRecipe)
    async def unknown_recipe(_request: Request, error: UnknownRecipe) -> JSONResponse:
        return error_response(status.HTTP_422_UNPROCESSABLE_CONTENT, "unknown_recipe", str(error))

    @app.exception_handler(UnknownBackend)
    async def unknown_backend(_request: Request, error: UnknownBackend) -> JSONResponse:
        return error_response(status.HTTP_422_UNPROCESSABLE_CONTENT, "unknown_backend", str(error))

    @app.exception_handler(BackendUnavailable)
    async def backend_unavailable(_request: Request, error: BackendUnavailable) -> JSONResponse:
        return error_response(status.HTTP_503_SERVICE_UNAVAILABLE, "backend_unavailable", str(error))

    @app.exception_handler(SubmissionRefused)
    async def submission_refused(_request: Request, error: SubmissionRefused) -> JSONResponse:
        return error_response(status.HTTP_403_FORBIDDEN, "submission_refused", str(error))

    @app.exception_handler(PreflightError)
    async def preflight_failed(_request: Request, error: PreflightError) -> JSONResponse:
        return error_response(status.HTTP_422_UNPROCESSABLE_CONTENT, "preflight_failed", str(error))

    @app.exception_handler(NotSubmitted)
    async def not_submitted(_request: Request, error: NotSubmitted) -> JSONResponse:
        return error_response(status.HTTP_502_BAD_GATEWAY, "not_submitted", str(error))

    @app.exception_handler(StockModelUnavailable)
    async def stock_model_unavailable(_request: Request, error: StockModelUnavailable) -> JSONResponse:
        return error_response(status.HTTP_422_UNPROCESSABLE_CONTENT, "stock_model_unavailable", str(error))

"""HTTP mapping for requests that need the engine while the service is disabled."""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse

from configs.inference import InferenceDisabledError


def inference_disabled_response(_request: Request, error: InferenceDisabledError) -> JSONResponse:
    """503: the request is valid, the service is switched off."""
    return JSONResponse(status_code=503, content={"detail": str(error)})

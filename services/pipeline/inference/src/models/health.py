"""Health/readiness response models (mirrors data-collection)."""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response model for health checks."""

    status: str

from __future__ import annotations

import uuid
from datetime import UTC, datetime


def new_job_id() -> str:
    return f"job-{uuid.uuid4().hex}"


def utc_now() -> datetime:
    return datetime.now(UTC)

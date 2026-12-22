from __future__ import annotations

import logging


class LoggingReconciliationObserver:
    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger(__name__)

    def timed_out(self, job_id: str, backend: str, operation: str) -> None:
        self._logger.warning(
            "Training reconciliation timed out for %s on %s: %s",
            job_id,
            backend,
            operation,
            extra={"job_id": job_id, "backend": backend, "operation": operation},
        )

    def runnable_timeout_exceeded(self, job_id: str, backend: str, timeout_seconds: int) -> None:
        self._logger.warning(
            "Training job cancelled after exceeding runnable timeout",
            extra={"job_id": job_id, "backend": backend, "timeout_seconds": timeout_seconds},
        )

    def runtime_timeout_exceeded(self, job_id: str, backend: str, timeout_seconds: int) -> None:
        self._logger.warning(
            "Training job stopped after exceeding its runtime cap",
            extra={"job_id": job_id, "backend": backend, "timeout_seconds": timeout_seconds},
        )

    def reconcile_failed(self, job_id: str, backend: str, error: str) -> None:
        self._logger.error(
            "Training reconciliation failed for %s on %s: %s",
            job_id,
            backend,
            error,
            extra={"job_id": job_id, "backend": backend, "error": error},
        )

    def unplaceable_cancelled(self, job_id: str, backend: str, reason: str) -> None:
        self._logger.warning(
            "Training job %s cancelled: %s can never place it: %s",
            job_id,
            backend,
            reason,
            extra={"job_id": job_id, "backend": backend, "reason": reason},
        )

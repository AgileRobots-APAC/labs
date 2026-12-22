from __future__ import annotations

import logging

from training.adapters.observer import LoggingReconciliationObserver


def test_reconcile_failure_names_the_error_in_the_message(caplog) -> None:
    observer = LoggingReconciliationObserver(logging.getLogger("test.observer"))

    with caplog.at_level(logging.ERROR):
        observer.reconcile_failed("job-1", "aws_batch", "ExpiredTokenException: token expired")

    assert "job-1" in caplog.messages[0]
    assert "ExpiredTokenException: token expired" in caplog.messages[0]


def test_timeout_names_the_operation_in_the_message(caplog) -> None:
    observer = LoggingReconciliationObserver(logging.getLogger("test.observer"))

    with caplog.at_level(logging.WARNING):
        observer.timed_out("job-1", "aws_batch", "poll exceeded 60s")

    assert "poll exceeded 60s" in caplog.messages[0]


def test_unplaceable_cancellation_names_the_backend_reason(caplog) -> None:
    observer = LoggingReconciliationObserver(logging.getLogger("test.observer"))

    with caplog.at_level(logging.WARNING):
        observer.unplaceable_cancelled("job-1", "aws_batch", "MISCONFIGURATION:JOB_RESOURCE_REQUIREMENT")

    assert "job-1" in caplog.messages[0]
    assert "MISCONFIGURATION:JOB_RESOURCE_REQUIREMENT" in caplog.messages[0]

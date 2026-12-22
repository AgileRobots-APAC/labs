from __future__ import annotations

import logging
import threading

from training.adapters.publication_workers import ThreadedPublications


class BlockingPublisher:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.started = threading.Semaphore(0)
        self.release = threading.Event()
        self.finished = threading.Semaphore(0)
        self.error: Exception | None = None

    def publish(self, job_id: str) -> None:
        self.calls.append(job_id)
        self.started.release()
        try:
            self.release.wait(timeout=5)
            if self.error is not None:
                raise self.error
        finally:
            self.finished.release()


def wait_until_idle(publications: ThreadedPublications, job_id: str) -> None:
    for _ in range(500):
        if not publications.in_flight(job_id):
            return
        threading.Event().wait(0.01)
    raise AssertionError(f"{job_id} still in flight")


def test_a_job_never_has_two_publications_in_flight() -> None:
    publisher = BlockingPublisher()
    publications = ThreadedPublications(publisher.publish)

    publications.schedule("job-1")
    assert publisher.started.acquire(timeout=2)
    publications.schedule("job-1")
    publisher.release.set()
    assert publisher.finished.acquire(timeout=2)
    wait_until_idle(publications, "job-1")

    assert publisher.calls == ["job-1"]


def test_other_jobs_publish_while_one_is_in_flight() -> None:
    publisher = BlockingPublisher()
    publications = ThreadedPublications(publisher.publish)

    publications.schedule("job-1")
    publications.schedule("job-2")

    assert publisher.started.acquire(timeout=2)
    assert publisher.started.acquire(timeout=2)
    assert sorted(publisher.calls) == ["job-1", "job-2"]
    publisher.release.set()


def test_a_failed_worker_is_logged_with_its_error_and_frees_the_job(caplog) -> None:
    publisher = BlockingPublisher()
    publisher.error = OSError("disk full")
    publisher.release.set()
    publications = ThreadedPublications(publisher.publish)

    with caplog.at_level(logging.ERROR):
        publications.schedule("job-1")
        assert publisher.finished.acquire(timeout=2)
        wait_until_idle(publications, "job-1")

    assert any("job-1" in message and "disk full" in message for message in caplog.messages)
    publisher.error = None
    publications.schedule("job-1")
    assert publisher.finished.acquire(timeout=2)
    assert publisher.calls == ["job-1", "job-1"]

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)


class ThreadedPublications:
    """One daemon thread per publishing job; a restart resumes the job from its PUBLISHING record"""

    def __init__(self, publish: Callable[[str], None]) -> None:
        self._publish = publish
        self._lock = threading.Lock()
        self._in_flight: set[str] = set()

    def schedule(self, job_id: str) -> None:
        with self._lock:
            if job_id in self._in_flight:
                return
            self._in_flight.add(job_id)
        threading.Thread(target=self._run, args=(job_id,), name=f"training-publish-{job_id}", daemon=True).start()

    def in_flight(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._in_flight

    def _run(self, job_id: str) -> None:
        try:
            self._publish(job_id)
        except Exception as error:
            # the record stays PUBLISHING, so the next tick schedules it again
            logger.exception("Training publication failed for %s: %s", job_id, error, extra={"job_id": job_id})
        finally:
            with self._lock:
                self._in_flight.discard(job_id)

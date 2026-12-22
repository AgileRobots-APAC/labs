from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from pydantic import ValidationError

from training.adapters.atomic_file import replace_bytes
from training.application.errors import JobNotFound, StaleJobRecord, UnreadableJobRecord
from training.domain.models import SPEC_VERSION, STORED_RECORD_CONTEXT, JobRecord, JobState

logger = logging.getLogger(__name__)


class DuplicateJob(ValueError):
    pass


class UnsupportedSpecVersion(ValueError):
    pass


class JsonJobRepository:
    def __init__(self, root: Path, supported_spec_version: int = SPEC_VERSION) -> None:
        self._root = root
        self._supported_spec_version = supported_spec_version
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._root.mkdir(parents=True, exist_ok=True)

    def create(self, record: JobRecord) -> None:
        job_id = record.spec.job_id
        with self._lock_for(job_id):
            if self._record_path(job_id).exists():
                raise DuplicateJob(job_id)
            self._write(record)

    def save(self, record: JobRecord, *, expected: JobState) -> None:
        self._ensure_supported(record)
        job_id = record.spec.job_id
        path = self._record_path(job_id)
        with self._lock_for(job_id):
            try:
                # Only the state, so a record this version cannot fully parse still reports a conflict
                stored = JobState(json.loads(path.read_bytes())["state"])
            except FileNotFoundError:
                raise JobNotFound(job_id) from None
            except (ValueError, KeyError, TypeError) as error:
                raise UnreadableJobRecord(job_id, f"no readable state: {error!r}") from error
            if stored is not expected:
                raise StaleJobRecord(job_id, expected, stored)
            self._write(record)

    def get(self, job_id: str) -> JobRecord:
        path = self._record_path(job_id)
        with self._lock_for(job_id):
            try:
                return JobRecord.model_validate_json(path.read_bytes(), context=STORED_RECORD_CONTEXT)
            except FileNotFoundError:
                raise JobNotFound(job_id) from None
            except ValidationError as error:
                raise UnreadableJobRecord(job_id, str(error)) from error

    def list(self) -> list[JobRecord]:
        records = []
        for path in self._root.glob("job-*/record.json"):
            try:
                records.append(self.get(path.parent.name))
            except UnreadableJobRecord as error:
                # One record from a removed recipe must not hide every other job from the API and the reconciler
                logger.warning("skipping unreadable job record %s: %s", path, error)
        return sorted(records, key=lambda record: record.created_at)

    def _write(self, record: JobRecord) -> None:
        self._ensure_supported(record)
        job_dir = self._root / record.spec.job_id
        replace_bytes(job_dir / "record.json", record.model_dump_json(indent=2).encode())

    def _record_path(self, job_id: str) -> Path:
        if not job_id.startswith("job-") or "/" in job_id:
            raise JobNotFound(job_id)
        return self._root / job_id / "record.json"

    def _ensure_supported(self, record: JobRecord) -> None:
        if record.spec.spec_version > self._supported_spec_version:
            raise UnsupportedSpecVersion(
                f"spec version {record.spec.spec_version} exceeds supported version {self._supported_spec_version}"
            )

    def _lock_for(self, job_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(job_id, threading.Lock())

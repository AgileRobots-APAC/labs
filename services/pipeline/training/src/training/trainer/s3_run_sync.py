from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from pipeline_artifacts.manifest import RUN_COMPLETE_MARKER
from pipeline_artifacts.refs import parse_ref
from pipeline_artifacts.s3 import list_s3_keys

from training.domain.models import CHECKPOINT_COMPLETE, RUN_FAILURE_REASON
from training.trainer.tracking_store import STAGED_TRACKING_STORE, TRACKING_DATABASES


class S3TransferClient(Protocol):
    def list_objects_v2(self, **kwargs: object) -> dict[str, Any]: ...

    def download_file(self, bucket: str, key: str, destination: str) -> None: ...

    def upload_file(self, source: str, bucket: str, key: str) -> None: ...


class S3RunSync:
    def __init__(self, client: S3TransferClient, run_ref: str) -> None:
        parsed = parse_ref(run_ref)
        if parsed.scheme != "s3":
            raise ValueError(f"private run ref must use s3, got {parsed.scheme}")
        bucket, separator, prefix = parsed.value.partition("/")
        if not separator or not bucket or not prefix:
            raise ValueError(f"invalid private run ref {run_ref!r}")
        self._client = client
        self._bucket = bucket
        self._prefix = prefix.rstrip("/")
        # checkpoints already confirmed in S3 (restored or uploaded this run); re-checking on
        # every poll tick would re-upload multi-GB payloads for as long as the run keeps going
        self._synced_checkpoints: set[str] = set()
        # Each snapshot replaces its file whole, so an unchanged identity means an unchanged copy
        self._synced_tracking: dict[str, tuple[int, int, int]] = {}

    def restore(self, run: Path) -> None:
        keys = self._keys()
        committed_prefixes = {
            key.removesuffix(f"/{CHECKPOINT_COMPLETE}") for key in keys if key.endswith(f"/{CHECKPOINT_COMPLETE}")
        }
        for key in keys:
            if any(key == prefix or key.startswith(f"{prefix}/") for prefix in committed_prefixes):
                self._download(run, key)
        for prefix in committed_prefixes:
            self._synced_checkpoints.add(prefix.removeprefix(f"{self._prefix}/"))
        for key in keys:
            relative = key.removeprefix(f"{self._prefix}/")
            if _is_staged_tracking_database(relative):
                self._synced_tracking[relative] = _identity(self._download(run, key))

    def upload(self, run: Path, *, complete: bool) -> None:
        if not run.exists():
            return
        # Before the checkpoints: seeding truncates a newer store, but cannot refill one older than the resumed step
        self._upload_tracking_store(run)
        self._upload_checkpoints(run)
        for name in ("progress.jsonl", "measurements.json", RUN_FAILURE_REASON):
            path = run / name
            if path.is_file():
                self._upload(run, path)
        if complete and (run / RUN_COMPLETE_MARKER).is_file():
            self._upload(run, run / RUN_COMPLETE_MARKER)

    def _upload_tracking_store(self, run: Path) -> None:
        for path in sorted(run.glob(f"{STAGED_TRACKING_STORE}/{TRACKING_DATABASES}")):
            relative = path.relative_to(run).as_posix()
            identity = _identity(path)
            if self._synced_tracking.get(relative) == identity:
                continue
            self._upload(run, path)
            self._synced_tracking[relative] = identity

    def _upload_checkpoints(self, run: Path) -> None:
        for marker in sorted(run.glob(f"checkpoints/*/{CHECKPOINT_COMPLETE}")):
            checkpoint = marker.parent
            relative_checkpoint = checkpoint.relative_to(run).as_posix()
            if relative_checkpoint in self._synced_checkpoints:
                continue
            payloads = sorted(path for path in checkpoint.rglob("*") if path.is_file() and path != marker)
            for path in payloads:
                self._upload(run, path)
            self._upload(run, marker)
            self._synced_checkpoints.add(relative_checkpoint)

    def _keys(self) -> list[str]:
        return list_s3_keys(self._client, self._bucket, f"{self._prefix}/")

    def _upload(self, run: Path, path: Path) -> None:
        relative = path.relative_to(run).as_posix()
        self._client.upload_file(str(path), self._bucket, f"{self._prefix}/{relative}")

    def _download(self, run: Path, key: str) -> Path:
        destination = _safe_path(run, key.removeprefix(f"{self._prefix}/"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self._bucket, key, str(destination))
        return destination


def _is_staged_tracking_database(relative: str) -> bool:
    path = PurePosixPath(relative)
    return path.parent == PurePosixPath(STAGED_TRACKING_STORE) and path.match(TRACKING_DATABASES)


def _identity(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def _safe_path(root: Path, relative: str) -> Path:
    parts = PurePosixPath(relative).parts
    if not relative or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"unsafe S3 run object suffix {relative!r}")
    return root.joinpath(*parts)

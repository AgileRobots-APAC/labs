from __future__ import annotations

import os
import shutil
import tarfile
import uuid
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, cast

from pipeline_artifacts.hub import _mark_complete, _snapshot_download
from pipeline_artifacts.manifest import COMPLETION_MARKERS, STAGE_COMPLETE_MARKER
from pipeline_artifacts.s3 import list_s3_keys


class Resolver(Protocol):
    scheme: str

    def resolve(self, value: str, root: Path) -> str: ...

    def staged(self, value: str, root: Path) -> str | None: ...


class S3Client(Protocol):
    def list_objects_v2(self, **kwargs: object) -> dict[str, Any]: ...

    def download_file(self, bucket: str, key: str, destination: str) -> None: ...


class LocalResolver:
    """A present path stays as is; a tar archive is staged into the sibling dir named by its stem."""

    scheme = "local"

    def resolve(self, value: str, root: Path) -> str:
        source = root / _contained_ref(value)
        if not source.exists():
            raise FileNotFoundError(f"local checkpoint {value!r} not found under shared checkpoints dir {str(root)!r}")
        relative = extracted_ref(value) if source.is_file() else None
        if relative is None:
            return value
        target = root / relative
        if _is_staged(target):
            return relative
        if target.exists():
            raise FileExistsError(
                f"cannot extract {value!r}: {relative!r} already exists and is not a staged extraction"
            )
        _stage_into(target, lambda directory: _extract_tar(source, directory))
        return relative

    def staged(self, value: str, root: Path) -> str | None:
        source = root / _contained_ref(value)
        relative = extracted_ref(value) if source.is_file() else None
        if relative is not None:
            return relative if _is_staged(root / relative) else None
        return value if source.exists() else None


class HubResolver:
    scheme = "hub"

    def resolve(self, value: str, root: Path) -> str:
        repo, subdirectory = _parse_hub_value(value)
        relative, allow_patterns = _relative_ref(repo, subdirectory)
        target = root / relative
        if _is_staged(target):
            return relative

        local_dir = root / _slug(repo)
        local_dir.mkdir(parents=True, exist_ok=True)

        _snapshot_download(repo, local_dir, allow_patterns=allow_patterns)
        if not target.is_dir() or not any(target.iterdir()):
            raise FileNotFoundError(
                f"download of {value!r} did not produce expected checkpoint dir {relative!r} under {str(root)!r}"
            )
        _mark_complete(target)
        return relative

    def staged(self, value: str, root: Path) -> str | None:
        repo, subdirectory = _parse_hub_value(value)
        relative, _ = _relative_ref(repo, subdirectory)
        return relative if _is_staged(root / relative) else None


class S3Resolver:
    scheme = "s3"

    def __init__(self, client: S3Client | None = None) -> None:
        self._client = client

    def resolve(self, value: str, root: Path) -> str:
        bucket, prefix = _parse_s3_value(value)
        relative = _s3_relative_ref(bucket, prefix)
        target = root / relative
        if _is_staged(target):
            return relative

        client = self._client or _default_s3_client()
        keys = list_s3_keys(client, bucket, f"{prefix}/")
        marker_keys = {f"{prefix}/{name}" for name in COMPLETION_MARKERS}
        if not marker_keys.intersection(keys):
            raise FileNotFoundError(f"s3 artifact {value!r} has no completion object")

        def download(directory: Path) -> None:
            for key in keys:
                suffix = key.removeprefix(f"{prefix}/")
                destination = _safe_download_path(directory, suffix)
                destination.parent.mkdir(parents=True, exist_ok=True)
                client.download_file(bucket, key, str(destination))

        _stage_into(target, download)
        return relative

    def staged(self, value: str, root: Path) -> str | None:
        bucket, prefix = _parse_s3_value(value)
        relative = _s3_relative_ref(bucket, prefix)
        return relative if _is_staged(root / relative) else None


def _parse_hub_value(value: str) -> tuple[str, str]:
    repo, _, subdirectory = value.partition("@")
    if not repo:
        raise ValueError(f"hub ref missing repo id: {value!r}")
    return repo, subdirectory


def _slug(repo: str) -> str:
    return repo.replace("/", "__")


def _relative_ref(repo: str, subdirectory: str) -> tuple[str, list[str] | None]:
    slug = _slug(repo)
    if subdirectory and subdirectory != "root":
        return _contained_ref(f"{slug}/{subdirectory}"), [f"{subdirectory}/*"]
    return _contained_ref(slug), None


def _contained_ref(relative: str) -> str:
    """``relative`` unchanged, refused when joining it onto the staging root could name a path outside it."""
    path = PurePosixPath(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"ref {relative!r} does not stay inside the staging root")
    return relative


def _is_staged(target: Path) -> bool:
    return (target / STAGE_COMPLETE_MARKER).is_file()


def _stage_into(target: Path, fill: Callable[[Path], None]) -> None:
    """Fill a hidden sibling of ``target``, then publish it marked complete in one rename."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        fill(temporary)
        (temporary / STAGE_COMPLETE_MARKER).write_bytes(b"")
        if target.exists():
            shutil.rmtree(target)
        os.replace(temporary, target)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


_ARCHIVE_SUFFIX = ".tar"


def extracted_ref(value: str) -> str | None:
    """The sibling ref an archive ref stages into, or None when ``value`` names no archive."""
    return value.removesuffix(_ARCHIVE_SUFFIX) if value.endswith(_ARCHIVE_SUFFIX) else None


def _extract_tar(source: Path, destination: Path) -> None:
    with tarfile.open(source) as archive:
        # "data" refuses absolute paths, escaping links and device files a crafted archive could carry
        archive.extractall(destination, filter="data")


def _parse_s3_value(value: str) -> tuple[str, str]:
    bucket, separator, prefix = value.partition("/")
    if not separator or not bucket or not prefix or prefix.startswith("/"):
        raise ValueError(f"invalid s3 ref {value!r}; expected bucket/prefix")
    parts = PurePosixPath(prefix).parts
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"invalid s3 prefix {prefix!r}")
    return bucket, "/".join(parts)


def _s3_relative_ref(bucket: str, prefix: str) -> str:
    return "s3__" + "__".join((bucket, *PurePosixPath(prefix).parts))


def _safe_download_path(root: Path, suffix: str) -> Path:
    parts = PurePosixPath(suffix).parts
    if not suffix or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"unsafe s3 object key suffix {suffix!r}")
    return root.joinpath(*parts)


def _default_s3_client() -> S3Client:
    try:
        import boto3  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError("s3 artifact support requires the pipeline-artifacts[s3] extra") from error
    return cast(S3Client, boto3.client("s3"))

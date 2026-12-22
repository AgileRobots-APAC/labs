"""The claim-check payload a Batch job is launched from, shared by the service and the trainer."""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import ValidationError

from training.domain.models import JobSpec, StrictModel


class LaunchDocumentRefused(ValueError):
    pass


class LaunchDocument(StrictModel):
    launch_version: Literal[1] = 1
    spec: JobSpec
    argv: tuple[str, ...]


def encode_launch_document(document: LaunchDocument) -> tuple[bytes, str]:
    """The document's bytes and their sha256 hex digest."""
    content = document.model_dump_json().encode()
    return content, hashlib.sha256(content).hexdigest()


def read_launch_document(content: bytes, expected_sha256: str) -> LaunchDocument:
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected_sha256:
        raise LaunchDocumentRefused(f"launch document has sha256 {actual}, expected sha256 {expected_sha256}")
    try:
        return LaunchDocument.model_validate_json(content)
    except ValidationError as error:
        raise LaunchDocumentRefused(f"invalid launch document: {error}") from error

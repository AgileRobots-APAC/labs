from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    TypeAdapter,
    field_validator,
    model_validator,
)

MANIFEST_FILENAME = ".labs-manifest.json"
STAGE_COMPLETE_MARKER = ".stage_complete"
PUBLICATION_COMPLETE_MARKER = ".publication_complete"
CHECKPOINT_COMPLETE_MARKER = ".checkpoint_complete"
RUN_COMPLETE_MARKER = ".run_complete"
COMPLETION_MARKERS = frozenset(
    {STAGE_COMPLETE_MARKER, CHECKPOINT_COMPLETE_MARKER, PUBLICATION_COMPLETE_MARKER, RUN_COMPLETE_MARKER}
)

ArtifactKind = Literal["dataset", "checkpoint"]
DatasetFormat = Literal["lerobot"]
Sha256Digest = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def content_digest(value: object) -> str:
    return f"sha256:{hashlib.sha256(canonical_json(value)).hexdigest()}"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Producer(_StrictModel):
    service: str
    version: str  # git sha of the writing service
    # set by dataset-import: the path or "hf:<repo>@<revision>" copied from; never set by a service's own build/train
    source: str | None = None


class ManifestFile(_StrictModel):
    path: str
    size: NonNegativeInt
    sha256: Sha256Hex

    @field_validator("path")
    @classmethod
    def _payload_path(cls, path: str) -> str:
        # split rather than PurePosixPath, which silently normalises "a//b" and "./a"
        if any(part in {"", ".", ".."} for part in path.split("/")):
            raise ValueError(f"file path {path!r} must be relative and normalised")
        if path == MANIFEST_FILENAME or path in COMPLETION_MARKERS:
            raise ValueError(f"file path {path!r} is manifest bookkeeping, not payload")
        return path


class DatasetEpisode(_StrictModel):
    index: NonNegativeInt
    task: str
    length: PositiveInt


class FrozenPolicyContract(_StrictModel):
    policy_type: str
    content: dict[str, object]
    digest: Sha256Digest

    @model_validator(mode="after")
    def _digest_matches_content(self) -> FrozenPolicyContract:
        actual = content_digest(self.content)
        if self.digest != actual:
            raise ValueError(f"policy contract digest {self.digest} does not match its content ({actual})")
        return self


class DatasetDetails(_StrictModel):
    format: DatasetFormat
    codebase_version: str
    fps: PositiveInt
    episodes: tuple[DatasetEpisode, ...]
    source_episode_ids: tuple[str, ...]
    policy_contract: FrozenPolicyContract

    @field_validator("episodes")
    @classmethod
    def _unique_episode_indices(cls, episodes: tuple[DatasetEpisode, ...]) -> tuple[DatasetEpisode, ...]:
        duplicates = _duplicates(str(episode.index) for episode in episodes)
        if duplicates:
            raise ValueError(f"duplicate episode index: {', '.join(duplicates)}")
        return episodes


class CheckpointDetails(_StrictModel):
    job_id: str
    recipe_id: str
    policy_family: str
    step: NonNegativeInt
    dataset_manifest_digest: Sha256Digest
    policy_interface_digest: Sha256Digest
    checkpoint_schema: PositiveInt
    trainer_version: str
    image_digest: Sha256Digest


class _ManifestBase(_StrictModel):
    manifest_version: Literal[1]
    producer: Producer
    files: tuple[ManifestFile, ...] = Field(min_length=1)

    @field_validator("files")
    @classmethod
    def _sorted_unique_files(cls, files: tuple[ManifestFile, ...]) -> tuple[ManifestFile, ...]:
        # sorted on construction so the digest does not depend on the writer's listing order
        duplicates = _duplicates(file.path for file in files)
        if duplicates:
            raise ValueError(f"duplicate file path: {', '.join(duplicates)}")
        return tuple(sorted(files, key=lambda file: file.path))


class DatasetManifest(_ManifestBase):
    kind: Literal["dataset"] = "dataset"
    dataset: DatasetDetails


class CheckpointManifest(_ManifestBase):
    kind: Literal["checkpoint"] = "checkpoint"
    checkpoint: CheckpointDetails


ArtifactManifest = Annotated[DatasetManifest | CheckpointManifest, Field(discriminator="kind")]
_MANIFEST_ADAPTER: TypeAdapter[DatasetManifest | CheckpointManifest] = TypeAdapter(ArtifactManifest)


def parse_manifest(raw: bytes) -> DatasetManifest | CheckpointManifest:
    return _MANIFEST_ADAPTER.validate_json(raw)


def serialize_manifest(manifest: DatasetManifest | CheckpointManifest) -> bytes:
    return canonical_json(manifest.model_dump(mode="json")) + b"\n"


def manifest_digest(manifest: DatasetManifest | CheckpointManifest) -> str:
    return content_digest(manifest.model_dump(mode="json"))


_FILES_ADAPTER: TypeAdapter[tuple[ManifestFile, ...]] = TypeAdapter(tuple[ManifestFile, ...])


def serialize_files(files: Iterable[ManifestFile]) -> bytes:
    """A bare file list, for a producer that hashes before the rest of its manifest is known"""
    return _FILES_ADAPTER.dump_json(tuple(files)) + b"\n"


def parse_files(raw: bytes) -> tuple[ManifestFile, ...]:
    return _FILES_ADAPTER.validate_json(raw)


def _duplicates(values: Iterable[str]) -> list[str]:
    return sorted(value for value, count in Counter(values).items() if count > 1)

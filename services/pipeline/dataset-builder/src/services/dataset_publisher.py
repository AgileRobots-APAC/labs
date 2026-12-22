"""Builds a verified `DatasetManifest` for a dataset (built or imported) and promotes it into place atomically."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pipeline_artifacts.manifest import (
    COMPLETION_MARKERS,
    MANIFEST_FILENAME,
    STAGE_COMPLETE_MARKER,
    DatasetDetails,
    DatasetEpisode,
    DatasetFormat,
    DatasetManifest,
    FrozenPolicyContract,
    ManifestFile,
    Producer,
    content_digest,
    serialize_manifest,
)
from pipeline_configs import PolicyContract

_HASH_CHUNK_SIZE = 1 << 20


@dataclass(frozen=True)
class BuiltDataset:
    """What `build_dataset_manifest` needs to know about a dataset, whichever producer assembled it."""

    producer_service: str
    producer_version: str
    policy_type: str
    contract: PolicyContract
    format: DatasetFormat
    codebase_version: str
    fps: int
    episodes: Sequence[DatasetEpisode]
    source_episode_ids: Sequence[str]
    producer_source: str | None = None


def build_dataset_manifest(built_dir: Path, built: BuiltDataset) -> DatasetManifest:
    """Hashes every payload file under `built_dir` and freezes the contract it was built against."""
    contract_content = built.contract.model_dump(mode="json")
    return DatasetManifest(
        manifest_version=1,
        producer=Producer(service=built.producer_service, version=built.producer_version, source=built.producer_source),
        files=_manifest_files(built_dir),
        dataset=DatasetDetails(
            format=built.format,
            codebase_version=built.codebase_version,
            fps=built.fps,
            episodes=tuple(built.episodes),
            source_episode_ids=tuple(built.source_episode_ids),
            policy_contract=FrozenPolicyContract(
                policy_type=built.policy_type,
                content=contract_content,
                digest=content_digest(contract_content),
            ),
        ),
    )


def promote_built_dataset(temporary_dir: Path, destination_dir: Path, manifest: DatasetManifest) -> None:
    """Writes the manifest, atomically promotes `temporary_dir` to `destination_dir`, then marks it complete."""
    (temporary_dir / MANIFEST_FILENAME).write_bytes(serialize_manifest(manifest))
    if destination_dir.exists():
        if destination_dir.is_dir() and not destination_dir.is_symlink():
            shutil.rmtree(destination_dir)
        else:
            destination_dir.unlink()
    destination_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir.replace(destination_dir)
    (destination_dir / STAGE_COMPLETE_MARKER).write_bytes(b"")


def _manifest_files(built_dir: Path) -> tuple[ManifestFile, ...]:
    excluded = {MANIFEST_FILENAME} | COMPLETION_MARKERS
    return tuple(
        ManifestFile(path=relative, size=path.stat().st_size, sha256=_sha256(path))
        for path in sorted(built_dir.rglob("*"))
        if path.is_file() and (relative := path.relative_to(built_dir).as_posix()) not in excluded
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()

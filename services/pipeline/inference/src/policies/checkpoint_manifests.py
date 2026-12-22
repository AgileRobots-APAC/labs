"""A published checkpoint's manifest: its provenance, and whether it fits the policy about to load it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from loguru import logger
from pipeline_artifacts.manifest import (
    COMPLETION_MARKERS,
    MANIFEST_FILENAME,
    CheckpointManifest,
    manifest_digest,
    parse_manifest,
)
from pipeline_configs import POLICY_INTERFACE_SUMMARY, policy_contract_filename
from pydantic import ValidationError

_FAMILY = "policy_family"
_INTERFACE = "policy_interface_digest"


class CheckpointManifestError(ValueError):
    """A manifest that cannot vouch for its checkpoint: unreadable, not a checkpoint's, or still publishing."""


class CheckpointRefError(ValueError):
    """A checkpoint ref that resolves outside its policy's staging root."""


@dataclass(frozen=True)
class Mismatch:
    """A manifest field that differs from what the load requested."""

    field: str
    checkpoint: str
    requested: str
    overridable: bool


class CheckpointIncompatibleError(Exception):
    """A checkpoint trained for another policy family or interface."""

    def __init__(self, policy_type: str, mismatches: list[Mismatch], *, job_id: str) -> None:
        """Name every differing field, so one refusal shows the whole gap."""
        self.mismatches = mismatches
        self.overridable = all(m.overridable for m in mismatches)
        contract = Path(policy_contract_filename(policy_type)).name
        reasons = "; ".join(_describe(m, contract) for m in mismatches)
        hint = (
            f". Compare job {job_id}'s training contract with {contract} before using allow_contract_mismatch"
            if self.overridable
            else ""
        )
        super().__init__(f"checkpoint from job {job_id} is incompatible with {policy_type!r}: {reasons}{hint}")


def _describe(mismatch: Mismatch, contract: str) -> str:
    if mismatch.field == _FAMILY:
        return f"it was trained for {mismatch.checkpoint}, not {mismatch.requested}"
    if mismatch.field == _INTERFACE:
        # The manifest keeps only the digest, so the differing fields can be named but not pinpointed
        return (
            f"it was trained on another interface than {contract}, which covers {POLICY_INTERFACE_SUMMARY} "
            f"(checkpoint {mismatch.checkpoint}, deployed {mismatch.requested})"
        )
    return f"{mismatch.field}: checkpoint {mismatch.checkpoint}, requested {mismatch.requested}"


@dataclass(frozen=True)
class CheckpointProvenance:
    """The producing run, as the manifest records it."""

    job_id: str
    dataset_manifest_digest: str
    step: int
    manifest_digest: str

    @classmethod
    def of(cls, manifest: CheckpointManifest) -> CheckpointProvenance:
        """Project a manifest."""
        return cls(
            job_id=manifest.checkpoint.job_id,
            dataset_manifest_digest=manifest.checkpoint.dataset_manifest_digest,
            step=manifest.checkpoint.step,
            manifest_digest=manifest_digest(manifest),
        )


def has_manifest(directory: Path) -> bool:
    """Whether ``directory`` is a published output rather than a legacy or Hub checkpoint."""
    return (directory / MANIFEST_FILENAME).is_file()


def is_published(directory: Path) -> bool:
    """Training writes the completion marker after the manifest, so a manifest alone is mid-publication."""
    return any((directory / marker).is_file() for marker in COMPLETION_MARKERS)


def read_checkpoint_manifest(directory: Path) -> CheckpointManifest:
    """Parse the manifest at ``directory``."""
    try:
        manifest = parse_manifest((directory / MANIFEST_FILENAME).read_bytes())
    except (OSError, ValidationError) as error:
        raise CheckpointManifestError(f"{directory}: unreadable {MANIFEST_FILENAME}: {error}") from error
    if not isinstance(manifest, CheckpointManifest):
        raise CheckpointManifestError(f"{directory}: {MANIFEST_FILENAME} describes a {manifest.kind}, not a checkpoint")
    return manifest


def checkpoint_path(staging_root: Path, checkpoint: str) -> Path:
    """Resolve ``checkpoint`` under ``staging_root``, refusing one that escapes it."""
    root = staging_root.resolve()
    # ``..``, an absolute ref or an escaping symlink would load another policy's checkpoint unchecked
    target = (root / checkpoint).resolve()
    if target == root or not target.is_relative_to(root):
        raise CheckpointRefError(f"checkpoint {checkpoint!r} resolves outside the staging root {staging_root}")
    return target


def published_manifest(staging_root: Path, checkpoint: str) -> CheckpointManifest | None:
    """The manifest of the output holding ``checkpoint``, or None for a legacy or Hub checkpoint.

    Ancestors count too, so loading a path inside a published output never skips its check.
    """
    root = staging_root.resolve()
    target = checkpoint_path(root, checkpoint)
    directory = target if target.is_dir() else target.parent
    while directory != root and directory.is_relative_to(root):
        if has_manifest(directory):
            if not is_published(directory):
                raise CheckpointManifestError(f"{directory}: not completely published, it has no completion marker")
            return read_checkpoint_manifest(directory)
        directory = directory.parent
    return None


def refuse_incompatible(
    manifest: CheckpointManifest, policy_type: str, interface_digest: str, *, allow_contract_mismatch: bool
) -> None:
    """Raise unless ``manifest`` was trained for ``policy_type`` on the deployment's interface."""
    details = manifest.checkpoint
    mismatches = []
    if details.policy_family != policy_type:
        mismatches.append(Mismatch(_FAMILY, repr(details.policy_family), repr(policy_type), overridable=False))
    if details.policy_interface_digest != interface_digest:
        mismatches.append(Mismatch(_INTERFACE, details.policy_interface_digest, interface_digest, overridable=True))
    if not mismatches:
        return
    if allow_contract_mismatch and all(mismatch.overridable for mismatch in mismatches):
        logger.warning(f"Operator override: loading job {details.job_id}'s checkpoint despite {mismatches}")
        return
    raise CheckpointIncompatibleError(policy_type, mismatches, job_id=details.job_id)

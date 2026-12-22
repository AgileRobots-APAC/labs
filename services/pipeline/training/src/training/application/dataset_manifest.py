"""Pins a dataset by its manifest at submit: an inventory check against a listing, never a hash."""

from __future__ import annotations

from collections.abc import Mapping

from pipeline_artifacts.manifest import (
    MANIFEST_FILENAME,
    STAGE_COMPLETE_MARKER,
    DatasetManifest,
    manifest_digest,
    parse_manifest,
)
from pipeline_artifacts.manifest_verification import dataset_inventory_violations
from pipeline_configs import PolicyContract, policy_interface_digest
from pydantic import ValidationError

from training.application.errors import PreflightError
from training.application.ports import ManifestedDataset
from training.domain.models import PolicyContractSnapshot


def verified_dataset(dataset_uri: str, raw_manifest: bytes | None, sizes: Mapping[str, int]) -> ManifestedDataset:
    """`sizes` lists every file under the dataset root by relative path, bookkeeping included"""
    if raw_manifest is None:
        raise PreflightError(f"dataset {dataset_uri} has no {MANIFEST_FILENAME}; give it one with task dataset-import")
    if STAGE_COMPLETE_MARKER not in sizes:
        raise PreflightError(f"dataset {dataset_uri} is incomplete: no {STAGE_COMPLETE_MARKER}")
    try:
        manifest = parse_manifest(raw_manifest)
        if not isinstance(manifest, DatasetManifest):
            raise PreflightError(f"{dataset_uri}: {MANIFEST_FILENAME} describes a {manifest.kind}, not a dataset")
        contract = PolicyContract.model_validate(manifest.dataset.policy_contract.content)
    except ValidationError as error:
        raise PreflightError(f"{dataset_uri}: invalid {MANIFEST_FILENAME}: {error}") from error
    violations = dataset_inventory_violations(manifest, sizes)
    if violations:
        raise PreflightError(f"dataset {dataset_uri} does not match its manifest: {'; '.join(violations)}")
    frozen = manifest.dataset.policy_contract
    return ManifestedDataset(
        manifest_digest=manifest_digest(manifest),
        contract=PolicyContractSnapshot(content=frozen.content, digest=frozen.digest),
        policy_interface_digest=policy_interface_digest(contract),
        policy_type=frozen.policy_type,
    )

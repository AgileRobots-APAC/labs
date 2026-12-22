#!/usr/bin/env python3
"""CLI for `task dataset-import`: gives a dataset the builder never wrote the same verified manifest a build gets."""

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from loguru import logger
from pipeline_artifacts.dataset_reader import (
    DatasetStructureError,
    read_json,
    read_local_dataset_inventory,
    read_local_frame_ranges,
)
from pipeline_configs import PolicyContract

from lerobot_conversion.video_integrity import local_undecodable_frames
from logging_setup import setup_logging
from paths import DATASETS_ROOT
from services.dataset_import import import_violations, manifest_episodes, source_episode_ids
from services.dataset_publisher import BuiltDataset, build_dataset_manifest, promote_built_dataset
from services.episode_offsets import frame_range_violations
from services.undecodable_frames import undecodable_frame_violations

DEFAULT_DATASETS_ROOT = DATASETS_ROOT / "lerobot"
_MODALITY_PATH = Path("meta/modality.json")
# imports refuse anything else, same as training's DatasetStructureCheck
_REQUIRED_CODEBASE_VERSION = "v3.0"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Import a dataset dataset-builder did not produce, giving it a verified manifest"
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")
    parser.add_argument("--source", type=Path, required=True, help="Local directory holding the LeRobot v3.0 dataset")
    parser.add_argument(
        "--dataset-name", required=True, help=f"The dataset is written to {DEFAULT_DATASETS_ROOT}/<dataset-name>"
    )
    parser.add_argument(
        "--contract", type=Path, required=True, help="Policy contract YAML the imported dataset should match"
    )
    # required: training refuses a recipe other than the manifest's policy type, so a guess would mislabel it
    parser.add_argument("--policy-type", required=True, help="Policy family recorded in the manifest, e.g. gr00t")
    parser.add_argument("--source-hf-repo", help="Provenance only: the Hub repo --source was already fetched from")
    parser.add_argument("--source-hf-revision", help="Provenance only: the Hub revision (default: main)")

    args = parser.parse_args()
    args.output = DEFAULT_DATASETS_ROOT / args.dataset_name
    return args


def _make_readable(root: Path) -> None:
    """Give the copy a built dataset's modes, as the import runs as root and staging reads it as the user."""
    for path in (root, *root.rglob("*")):
        path.chmod(0o755 if path.is_dir() else 0o644)


def run_import(args: argparse.Namespace) -> None:
    """Copy, cross-check, manifest and promote `--source` into the dataset's directory."""
    if not args.source.is_dir():
        raise FileNotFoundError(f"--source is not a directory: {args.source}")

    destination: Path = args.output
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(
            f"Output directory is not empty: {destination}. "
            "Remove it or choose a different --dataset-name to avoid mixing with stale files."
        )
    temporary = destination.with_name(f".{destination.name}.tmp")
    if temporary.exists():
        shutil.rmtree(temporary)

    logger.info(f"Copying {args.source} into {temporary}")
    # symlinks=False dereferences a read-only source's symlinks (e.g. an HF cache), so their targets get hashed
    shutil.copytree(args.source, temporary, symlinks=False)
    _make_readable(temporary)

    try:
        contract = PolicyContract.from_yaml(args.contract)
        inventory = read_local_dataset_inventory(temporary)
        modality = _read_modality(temporary)

        # the frame-range and decode checks open the data and video files, so they wait for the structural checks
        violations = (
            import_violations(contract, inventory, modality, codebase_version=_REQUIRED_CODEBASE_VERSION)
            or frame_range_violations(inventory, lambda path: read_local_frame_ranges(temporary / path))
            or undecodable_frame_violations(inventory, local_undecodable_frames(temporary))
        )
        if violations:
            raise ValueError(f"dataset {args.source} failed import checks: {'; '.join(violations)}")

        manifest = build_dataset_manifest(
            temporary,
            BuiltDataset(
                producer_service="dataset-import",
                producer_version=os.environ.get("GIT_COMMIT", "unknown"),
                policy_type=args.policy_type,
                contract=contract,
                format="lerobot",
                codebase_version=_REQUIRED_CODEBASE_VERSION,
                fps=contract.policy.control_rate_hz,
                episodes=manifest_episodes(inventory),
                source_episode_ids=source_episode_ids(inventory),
                producer_source=_producer_source(args),
            ),
        )
        promote_built_dataset(temporary, destination, manifest)
    except Exception:
        if temporary.exists():
            try:
                shutil.rmtree(temporary)
                logger.info(f"Removed partial import at {temporary} due to failure")
            except OSError as cleanup_error:
                logger.error(f"Failed to remove partial import at {temporary}: {cleanup_error}")
        raise

    logger.info("Dataset import completed successfully")
    logger.info(f"Dataset directory: {destination}")


def _read_modality(dataset_dir: Path) -> dict[str, Any] | None:
    path = dataset_dir / _MODALITY_PATH
    if not path.is_file():
        return None
    return read_json(path.read_bytes(), str(_MODALITY_PATH))


def _producer_source(args: argparse.Namespace) -> str:
    if args.source_hf_repo:
        revision = args.source_hf_revision or "main"
        return f"hf:{args.source_hf_repo}@{revision}"
    return str(args.source)


def main() -> None:
    """Main CLI entry point."""
    args = parse_args()
    setup_logging(args.verbose)

    try:
        run_import(args)
    except (FileNotFoundError, ValueError, DatasetStructureError) as exc:
        logger.error(str(exc))
        sys.exit(1)
    except Exception as exc:
        logger.error(f"Dataset import failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

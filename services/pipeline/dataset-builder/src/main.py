#!/usr/bin/env python3
"""CLI entry point for dataset building from MCAP files."""

import argparse
import dataclasses
import os
import shutil
import sys
import tempfile
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from uuid import UUID

from loguru import logger
from pipeline_configs import PolicyContract

from cli_types import positive_int
from logging_setup import setup_logging
from models.dataset_build_request import DatasetBuildRequest
from paths import DATASETS_ROOT
from services.built_episodes import manifest_episodes, source_episode_ids
from services.dataset_builder import (
    UnsupportedDatasetFormatError,
    build_dataset,
    list_supported_formats,
)
from services.dataset_publisher import BuiltDataset, build_dataset_manifest, promote_built_dataset
from services.episode_discovery import (
    DEFAULT_EPISODES_DIR,
    DiscoveredEpisode,
    EpisodeFilter,
    discover_episodes,
)


def default_output_dir(dataset_format: str, dataset_name: str) -> Path:
    """Directory a dataset of this format and name is written to."""
    return DATASETS_ROOT / dataset_format / dataset_name


def _date_type(value: str) -> date:
    """Parse a YYYY-MM-DD string into a :class:`datetime.date`."""
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid date '{value}' (expected YYYY-MM-DD)") from exc


def add_discovery_filters(parser: argparse.ArgumentParser, title: str) -> argparse._ArgumentGroup:
    """Add the episode discovery flags, shared with find_defect_episodes so both select the same episodes."""
    filter_group = parser.add_argument_group(title)
    filter_group.add_argument(
        "--episodes-dir",
        type=Path,
        help=f"Root directory of processed episodes (default: {DEFAULT_EPISODES_DIR})",
    )
    filter_group.add_argument(
        "--from",
        dest="from_date",
        type=_date_type,
        metavar="YYYY-MM-DD",
        help="Include episodes recorded on or after this date (inclusive)",
    )
    filter_group.add_argument(
        "--to",
        dest="to_date",
        type=_date_type,
        metavar="YYYY-MM-DD",
        help="Include episodes recorded on or before this date (inclusive)",
    )
    filter_group.add_argument(
        "--task",
        action="append",
        dest="tasks",
        help="Filter by task description (case-insensitive substring, repeatable)",
    )
    filter_group.add_argument(
        "--episode-id",
        type=UUID,
        action="append",
        dest="episode_ids",
        help="Include a specific episode UUID (repeatable)",
    )
    filter_group.add_argument(
        "--exclude-id",
        type=UUID,
        action="append",
        dest="exclude_ids",
        help="Exclude a specific episode UUID (repeatable)",
    )
    filter_group.add_argument("--limit", type=positive_int, help="Maximum number of episodes to include")
    filter_group.add_argument(
        "--include-failed",
        action="store_true",
        help="Include episodes marked as failed (excluded by default)",
    )
    return filter_group


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments, ``sys.argv`` unless ``argv`` is given."""
    supported_formats = list_supported_formats()
    parser = argparse.ArgumentParser(
        description="Build dataset artifacts from processed MCAP episodes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
          Examples:
            # All processed episodes, built against <deployment-dir>/config_contract_gr00t.yml
            python src/main.py --dataset-name my_data --deployment-dir DIR --policy-type gr00t

            # Filter by date range
            python src/main.py --dataset-name may_data --deployment-dir DIR --policy-type gr00t \\
              --from 2026-05-01 --to 2026-05-31

            # Filter by task description
            python src/main.py --dataset-name pick_data --deployment-dir DIR --policy-type gr00t --task "Pick red box"

            # Explicit MCAP file(s)
            python src/main.py --dataset-name single_ep --deployment-dir DIR --policy-type gr00t --input episode.mcap

          Supported formats: {", ".join(supported_formats)}
        """,
    )

    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")
    parser.add_argument(
        "--format",
        default="lerobot",
        choices=supported_formats,
        help="Target dataset format (default: lerobot)",
    )
    parser.add_argument(
        "--dataset-name",
        required=True,
        help=f"Dataset name; the dataset is written to {DATASETS_ROOT}/<format>/<dataset-name>",
    )
    parser.add_argument(
        "--deployment-dir",
        type=Path,
        help="Path to a deployment directory (e.g. deployments/fr3_duo_example)",
    )
    # required: it gates modality.json and is recorded in the manifest, so a guess would mislabel the dataset
    parser.add_argument(
        "--policy-type",
        required=True,
        help="Policy model the contract targets, e.g. gr00t; selects config_contract_<policy-type>.yml "
        "when --policy-contract is not set explicitly",
    )
    parser.add_argument(
        "--policy-contract",
        type=Path,
        help="Path to the policy contract YAML file, which declares the cameras, state and action segments to "
        "extract (default: <deployment-dir>/config_contract_<policy-type>.yml)",
    )

    input_group = parser.add_argument_group("explicit input (mutually exclusive with discovery filters)")
    input_group.add_argument(
        "--input",
        "-i",
        type=Path,
        action="append",
        dest="inputs",
        help="Path to an MCAP file (repeatable). When given, discovery filters are ignored.",
    )

    filter_group = add_discovery_filters(parser, "discovery filters (mutually exclusive with --input)")
    filter_group.add_argument(
        "--dry-run",
        action="store_true",
        help="List matched episodes and exit without converting",
    )

    args = parser.parse_args(argv)

    # Mutual exclusivity: --input vs discovery filters
    has_inputs = bool(args.inputs)
    has_filters = any(
        [
            args.episodes_dir is not None,
            args.from_date,
            args.to_date,
            args.tasks,
            args.episode_ids,
            args.exclude_ids,
            args.limit,
            args.include_failed,
        ]
    )
    if has_inputs and has_filters:
        parser.error(
            "--input and discovery filters (--episodes-dir, --from, --to, --task, --episode-id, --exclude-id, "
            "--limit, --include-failed) are mutually exclusive"
        )
    if has_inputs and args.dry_run:
        parser.error("--dry-run only applies to discovery filters and cannot be combined with --input")

    args.output = default_output_dir(args.format, args.dataset_name)

    if args.episodes_dir is None:
        args.episodes_dir = DEFAULT_EPISODES_DIR
    if args.policy_contract is None:
        if args.deployment_dir is None:
            parser.error("--deployment-dir or --policy-contract is required")
        args.policy_contract = args.deployment_dir / f"config_contract_{args.policy_type}.yml"

    return args


def _resolve_explicit_inputs(inputs: list[Path]) -> tuple[Path, ...]:
    """Validate and return explicit ``--input`` MCAP paths."""
    for p in inputs:
        if not p.exists():
            raise FileNotFoundError(f"Input MCAP file not found: {p}")
        if p.suffix != ".mcap":
            raise ValueError(f"Input file must be a .mcap file: {p}")
    return tuple(inputs)


def discover_from_args(args: argparse.Namespace) -> list[DiscoveredEpisode]:
    """Run discovery with the filters :func:`add_discovery_filters` parsed."""
    episode_filter = EpisodeFilter(
        from_date=args.from_date,
        to_date=args.to_date,
        task_names=tuple(args.tasks) if args.tasks else (),
        episode_ids=tuple(args.episode_ids) if args.episode_ids else (),
        exclude_ids=tuple(args.exclude_ids) if args.exclude_ids else (),
        limit=args.limit,
        include_failed=args.include_failed,
    )
    # None unless --episodes-dir was given, so parse_args can reject it alongside --input
    return discover_episodes(args.episodes_dir or DEFAULT_EPISODES_DIR, episode_filter)


def _log_dry_run(episodes: list[DiscoveredEpisode]) -> None:
    """Log the episodes matched by discovery without converting them."""
    logger.info(f"Dry run: {len(episodes)} episode(s) matched")
    for ep in episodes:
        task = ep.task_description or "(unknown)"
        logger.info(f"  {ep.recorded_date}  {ep.episode_id}  task={task}  {ep.mcap_path}")


def run_build(args: argparse.Namespace) -> None:
    """Resolve inputs and build the dataset."""
    if args.inputs:
        mcap_files = _resolve_explicit_inputs(args.inputs)
    else:
        episodes = discover_from_args(args)
        if args.dry_run:
            _log_dry_run(episodes)
            return
        if not episodes:
            raise ValueError(
                f"No episodes found in {args.episodes_dir} matching the given filters. "
                "Use --dry-run to debug, or provide explicit --input paths."
            )
        mcap_files = tuple(ep.mcap_path for ep in episodes)

    logger.info(f"Building dataset '{args.dataset_name}' from {len(mcap_files)} episode(s)")

    request = DatasetBuildRequest(
        mcap_files=mcap_files,
        output_dir=args.output,
        target_format=args.format,
        dataset_name=args.dataset_name,
        policy_contract_path=args.policy_contract,
        policy_type=args.policy_type,
    )
    destination = request.output_dir

    if destination.exists() and any(destination.iterdir()):
        raise ValueError(
            f"Output directory is not empty: {destination}. "
            "Remove it or choose a different --dataset-name to avoid mixing with stale files."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    # a private sibling: the promote stays on one filesystem, and a failure removes only what this run made
    staging_root = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", suffix=".partial", dir=destination.parent))
    temporary = staging_root / destination.name
    build_request = dataclasses.replace(request, output_dir=temporary)

    try:
        result = build_dataset(build_request)
        contract = PolicyContract.from_yaml(request.policy_contract_path)
        manifest = build_dataset_manifest(
            temporary,
            BuiltDataset(
                producer_service="dataset-builder",
                producer_version=os.environ.get("GIT_COMMIT", "unknown"),
                policy_type=request.policy_type,
                contract=contract,
                format=result.format,
                codebase_version=result.format_version,
                fps=contract.policy.control_rate_hz,
                episodes=manifest_episodes(result.episode_metadata),
                source_episode_ids=source_episode_ids(result.episode_metadata),
            ),
        )
        promote_built_dataset(temporary, destination, manifest)
    except BaseException:
        try:
            shutil.rmtree(staging_root)
            logger.info(f"Removed partial dataset at {staging_root} due to failure during dataset creation")
        except OSError as cleanup_error:
            logger.error(f"Failed to remove partial dataset at {staging_root}: {cleanup_error}")
        raise
    staging_root.rmdir()

    logger.info("Dataset build completed successfully")
    logger.info(f"Dataset directory: {destination}")
    logger.info(f"Episodes converted: {len(result.episode_metadata)}")


def main() -> None:
    """Main CLI entry point."""
    args = parse_args()
    setup_logging(args.verbose)

    try:
        run_build(args)
    except (FileNotFoundError, ValueError, UnsupportedDatasetFormatError) as exc:
        logger.error(str(exc))
        sys.exit(1)
    except Exception as exc:
        logger.error(f"Dataset build failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

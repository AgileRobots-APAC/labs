#!/usr/bin/env python3
"""Find processed episodes the dataset builder cannot extract, without building a dataset."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from functools import cache
from pathlib import Path

from loguru import logger

from cli_types import positive_int
from episode_extraction.episode_extractor import EpisodeExtractor
from episode_extraction.policy_manifest import load_policy_manifest
from main import add_discovery_filters, discover_from_args
from services.episode_discovery import DiscoveredEpisode

DESCRIPTION = """\
Runs the builder's own extraction step (read MCAP, decode every camera, synchronize all modalities) on each selected
episode and lists the ones that raise. Nothing is encoded or written, so it is much faster than a build. Takes the
builder's discovery filters, so it checks the same episodes a build with those filters would.
"""


def _quiet_worker() -> None:
    """Drop the worker's log handlers: the extractor logs several lines per episode."""
    logger.remove()


@cache  # built once per worker process, on its first episode
def _extractor(contract_path: str) -> EpisodeExtractor:
    """Build the extractor from the policy contract, exactly as LeRobotConverter does."""
    manifest = load_policy_manifest(Path(contract_path))
    return EpisodeExtractor(manifest, manifest.contract.policy.control_rate_hz)


def _check_episode(contract_path: str, mcap_path: str) -> tuple[str, str | None, int, float]:
    """Extract one episode; return (mcap_path, error or None, synchronized frame count, seconds)."""
    started = time.monotonic()
    try:
        episode = _extractor(contract_path).extract(Path(mcap_path))
        return mcap_path, None, len(episode.observations), time.monotonic() - started
    except Exception as exc:  # any failure here is what we are looking for
        return mcap_path, f"{type(exc).__name__}: {exc}", 0, time.monotonic() - started


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--deployment-dir",
        type=Path,
        required=True,
        help="Deployment folder holding config_contract_<type>.yml, e.g. /workspace/deployments/<name>",
    )
    parser.add_argument("--policy-type", required=True, help="Contract to use: config_contract_<type>.yml")
    parser.add_argument(
        "--workers", type=positive_int, default=4, help="Parallel episodes; each needs several GB of RAM (default 4)"
    )
    add_discovery_filters(parser, "discovery filters")
    return parser.parse_args(argv)


def _report(damaged: list[tuple[str, str]], by_path: dict[str, DiscoveredEpisode], checked: int) -> None:
    """Print the damaged episodes found so far and the EXCLUDE_ID value that skips them."""
    total = len(by_path)
    print(f"\n===== SUMMARY: {checked - len(damaged)} OK, {len(damaged)} DAMAGED, {checked} of {total} checked =====")
    if not damaged:
        return
    damaged.sort(key=lambda item: (by_path[item[0]].recorded_date, item[0]))
    for path, error in damaged:
        ep = by_path[path]
        print(f"  {ep.recorded_date}  {ep.episode_id}\n      {error}\n      {path}")
    exclude = ",".join(str(by_path[path].episode_id) for path, _ in damaged)
    print("\nTo build the dataset without them, add this to `task dataset-builder-create`:")
    print(f"  EXCLUDE_ID={exclude}")


def main(argv: list[str]) -> int:
    """Check every selected episode and print the ones extraction rejects; return the process exit code."""
    args = _parse_args(argv)
    contract_path = args.deployment_dir / f"config_contract_{args.policy_type}.yml"
    if not contract_path.exists():
        print(f"Policy contract not found: {contract_path}", file=sys.stderr)
        return 2
    # a contract error would otherwise surface as every episode DAMAGED
    try:
        _extractor(str(contract_path))
    except Exception as exc:
        print(f"Cannot build the extractor from {contract_path}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    episodes = discover_from_args(args)
    by_path = {str(ep.mcap_path): ep for ep in episodes}
    total = len(episodes)
    print(f"Checking {total} episode(s) with {args.workers} worker(s); contract: {contract_path}", flush=True)
    if total == 0:
        return 0

    damaged: list[tuple[str, str]] = []
    done = 0
    started = time.monotonic()
    pool = ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("spawn"),
        initializer=_quiet_worker,
    )
    try:
        futures = [pool.submit(_check_episode, str(contract_path), path) for path in by_path]
        for future in as_completed(futures):
            path, error, frames, seconds = future.result()
            ep = by_path[path]
            done += 1
            status = "OK      " if error is None else "DAMAGED "
            detail = f"{frames} frames" if error is None else error
            elapsed_min = (time.monotonic() - started) / 60
            print(
                f"[{done:>3}/{total}] {status} {ep.recorded_date}  {ep.episode_id}  {detail}  "
                f"({seconds:.0f}s, {elapsed_min:.1f} min elapsed)",
                flush=True,
            )
            if error is not None:
                damaged.append((path, error))
    except BrokenProcessPool:
        _report(damaged, by_path, done)
        print(
            "\nA worker process died, most likely killed for lack of memory; the episodes above are only those "
            "checked before it. Run again with a lower --workers value (for example 2).",
            file=sys.stderr,
        )
        return 3
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    _report(damaged, by_path, done)
    if not damaged:
        print("No damaged episodes found; the dataset build should not stop on episode extraction.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

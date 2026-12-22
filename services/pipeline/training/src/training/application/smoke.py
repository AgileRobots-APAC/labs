from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from pipeline_artifacts.dataset_structure import EpisodeMeta, episodes_by_task
from pipeline_artifacts.refs import parse_ref

from training.application.errors import PreflightError
from training.domain.models import CheckpointRef, DatasetSplit


def smoke_episodes(
    episodes: Sequence[EpisodeMeta],
    *,
    minimum_per_task: int,
    frames_needed: int,
    split: DatasetSplit | None = None,
) -> tuple[int, ...]:
    """First `k` episodes of every task, with `k` widened until they fill one global batch."""
    groups = _task_groups(episodes, split)
    eval_fraction = split.eval_fraction if split is not None else 0.0
    largest_task = max((len(train) + len(evaluation) for train, evaluation in groups), default=0)
    per_task = min(minimum_per_task, largest_task)
    while per_task < largest_task and _frames(groups, per_task, eval_fraction) < frames_needed:
        per_task += 1
    picked = [_pick(train, evaluation, per_task, eval_fraction) for train, evaluation in groups]
    train_picks = sorted(episode.index for train, _ in picked for episode in train)
    eval_picks = sorted(episode.index for _, evaluation in picked for episode in evaluation)
    return tuple(train_picks + eval_picks)


def smoke_output(output: CheckpointRef, job_id: str, roots: Mapping[str, str]) -> CheckpointRef:
    scheme = parse_ref(output.uri).scheme
    try:
        root = roots[scheme]
    except KeyError:
        raise PreflightError(f"no smoke output root for scheme {scheme}") from None
    return CheckpointRef(uri=f"{root}/{job_id}")


def _task_groups(
    episodes: Sequence[EpisodeMeta], split: DatasetSplit | None
) -> list[tuple[list[EpisodeMeta], list[EpisodeMeta]]]:
    held_out = set(split.eval) if split is not None else set()
    excluded = set(split.test) if split is not None else set()
    return [
        (
            [episode for episode in task if episode.index not in held_out | excluded],
            [episode for episode in task if episode.index in held_out],
        )
        for task in episodes_by_task(episodes).values()
    ]


def _pick(
    train: list[EpisodeMeta], evaluation: list[EpisodeMeta], per_task: int, eval_fraction: float
) -> tuple[list[EpisodeMeta], list[EpisodeMeta]]:
    listed = min(per_task, len(train) + len(evaluation))
    eval_count = math.ceil(listed * eval_fraction)
    return train[: listed - eval_count], evaluation[:eval_count]


def _frames(groups: list[tuple[list[EpisodeMeta], list[EpisodeMeta]]], per_task: int, eval_fraction: float) -> int:
    picked = [_pick(train, evaluation, per_task, eval_fraction) for train, evaluation in groups]
    return sum(episode.length for train, evaluation in picked for episode in train + evaluation)

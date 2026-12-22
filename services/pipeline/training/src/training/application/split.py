from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

from pipeline_artifacts.dataset_structure import EpisodeMeta, episodes_by_task

from training.application.errors import PreflightError
from training.domain.models import DatasetSplit, SplitRequest


def assign_split(episodes: Sequence[EpisodeMeta], request: SplitRequest) -> DatasetSplit:
    """Seeded per-task hold-out: test first, then eval from the rest with lerobot's own ceil rule."""
    train: list[int] = []
    evaluation: list[int] = []
    test: list[int] = []
    for task_episodes in episodes_by_task(episodes).values():
        # A hash order rather than random.shuffle stays identical across Python versions
        shuffled = sorted(task_episodes, key=lambda episode: _order_key(request.seed, episode.index))
        test_count = math.ceil(len(shuffled) * request.test_fraction)
        remaining = shuffled[test_count:]
        # Must equal lerobot's ceil(n * eval_split) over the listed episodes, or it holds out a different set
        eval_count = math.ceil(len(remaining) * request.eval_fraction)
        test += [episode.index for episode in shuffled[:test_count]]
        evaluation += [episode.index for episode in remaining[:eval_count]]
        train += [episode.index for episode in remaining[eval_count:]]
    if not train:
        raise PreflightError(f"split leaves no training episodes out of {len(episodes)}")
    return DatasetSplit(
        **request.model_dump(),
        train=tuple(sorted(train)),
        eval=tuple(sorted(evaluation)),
        test=tuple(sorted(test)),
    )


def listed_episodes(split: DatasetSplit) -> tuple[int, ...]:
    return split.train + split.eval


def _order_key(seed: int, index: int) -> str:
    return hashlib.sha256(f"{seed}:{index}".encode()).hexdigest()

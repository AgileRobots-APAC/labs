from __future__ import annotations

import math

import pytest
from pipeline_artifacts.dataset_structure import EpisodeMeta
from pydantic import ValidationError

from training.application.errors import PreflightError
from training.application.split import assign_split, listed_episodes
from training.domain.models import DatasetSplit, SplitRequest


def _episodes(pick: int, place: int = 0) -> tuple[EpisodeMeta, ...]:
    tasks = ["pick"] * pick + ["place"] * place
    return tuple(EpisodeMeta(index=index, task=task, length=100) for index, task in enumerate(tasks))


def lerobot_eval_tail(listed: tuple[int, ...], tasks: dict[int, str], eval_split: float) -> set[int]:
    """lerobot 0.7.0 make_train_eval_datasets: last ceil(n * eval_split) listed episodes per first task."""
    per_task: dict[str, list[int]] = {}
    for index in listed:
        per_task.setdefault(tasks[index], []).append(index)
    return {index for group in per_task.values() for index in group[len(group) - math.ceil(len(group) * eval_split) :]}


def test_split_is_reproducible_for_a_seed_and_changes_with_it() -> None:
    episodes = _episodes(40)
    request = SplitRequest(eval_fraction=0.1, test_fraction=0.1, seed=7)

    assert assign_split(episodes, request) == assign_split(episodes, request)
    assert assign_split(episodes, request) != assign_split(episodes, request.model_copy(update={"seed": 8}))


def test_split_holds_out_test_first_then_eval_of_the_rest_per_task() -> None:
    split = assign_split(_episodes(pick=20, place=9), SplitRequest(eval_fraction=0.25, test_fraction=0.1, seed=1))

    # pick: 2 test (ceil 2.0), then ceil(18 * 0.25) = 5 eval; place: 1 test, then ceil(8 * 0.25) = 2 eval
    assert (len(split.test), len(split.eval), len(split.train)) == (3, 7, 19)
    assert set(split.train) | set(split.eval) | set(split.test) == set(range(29))
    assert (
        not set(split.train) & set(split.eval) | set(split.train) & set(split.test) | set(split.eval) & set(split.test)
    )


def test_seeded_order_does_not_hold_out_the_chronologically_last_episodes() -> None:
    split = assign_split(_episodes(40), SplitRequest(eval_fraction=0.1, test_fraction=0.1, seed=0))

    assert set(split.eval) | set(split.test) != set(range(32, 40))


def test_listed_episodes_make_lerobot_select_exactly_our_eval_set_and_never_the_test_set() -> None:
    episodes = _episodes(pick=23, place=11)
    split = assign_split(episodes, SplitRequest(eval_fraction=0.15, test_fraction=0.2, seed=3))
    tasks = {episode.index: episode.task for episode in episodes}

    listed = listed_episodes(split)

    assert not set(listed) & set(split.test)
    assert lerobot_eval_tail(listed, tasks, split.eval_fraction) == set(split.eval)


def test_split_without_an_eval_fraction_lists_only_training_episodes() -> None:
    split = assign_split(_episodes(10), SplitRequest(eval_fraction=0.0, test_fraction=0.2, seed=0))

    assert split.eval == ()
    assert listed_episodes(split) == split.train


def test_split_that_leaves_nothing_to_train_on_is_rejected() -> None:
    with pytest.raises(PreflightError, match="split leaves no training episodes out of 1"):
        assign_split(_episodes(1), SplitRequest(eval_fraction=0.5, test_fraction=0.0, seed=0))


@pytest.mark.parametrize(
    ("eval_fraction", "test_fraction"), [(1.0, 0.0), (0.0, 1.0), (0.6, 0.5), (0.0, 0.0), (-0.1, 0.1)]
)
def test_split_request_rejects_fractions_that_cannot_leave_training_data(eval_fraction, test_fraction) -> None:
    with pytest.raises(ValidationError):
        SplitRequest(eval_fraction=eval_fraction, test_fraction=test_fraction, seed=0)


def test_resolved_split_round_trips_through_json() -> None:
    split = assign_split(_episodes(12), SplitRequest(eval_fraction=0.2, test_fraction=0.1, seed=5))

    assert DatasetSplit.model_validate_json(split.model_dump_json()) == split

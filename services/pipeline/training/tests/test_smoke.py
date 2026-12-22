from __future__ import annotations

import pytest
from pipeline_artifacts.dataset_structure import EpisodeMeta
from test_split import lerobot_eval_tail

from training.application.errors import PreflightError
from training.application.smoke import smoke_episodes, smoke_output
from training.application.split import assign_split
from training.domain.models import CheckpointRef, SplitRequest


def _episodes(*tasks_and_lengths: tuple[str, int]) -> tuple[EpisodeMeta, ...]:
    return tuple(
        EpisodeMeta(index=index, task=task, length=length) for index, (task, length) in enumerate(tasks_and_lengths)
    )


def test_smoke_takes_the_first_episodes_of_every_task() -> None:
    episodes = _episodes(("pick", 100), ("place", 100), ("pick", 100), ("place", 100), ("pick", 100), ("place", 100))

    assert smoke_episodes(episodes, minimum_per_task=2, frames_needed=1) == (0, 1, 2, 3)


def test_smoke_widens_the_cap_until_one_full_global_batch_fits() -> None:
    episodes = _episodes(("pick", 50), ("pick", 50), ("pick", 50), ("pick", 50))

    # 2 x 50 frames cannot fill a 128-sample global batch, so every batch would be partial
    assert smoke_episodes(episodes, minimum_per_task=2, frames_needed=128) == (0, 1, 2)


def test_smoke_keeps_every_episode_when_the_dataset_is_smaller_than_one_batch() -> None:
    episodes = _episodes(("pick", 10), ("pick", 10))

    assert smoke_episodes(episodes, minimum_per_task=2, frames_needed=1000) == (0, 1)


@pytest.mark.parametrize(
    ("requested", "roots", "expected"),
    [
        ("local:gr00t-poc", {"local": "local:smoke"}, "local:smoke/job-1"),
        (
            "s3:bucket/published/gr00t-v1",
            {"local": "local:smoke", "s3": "s3:bucket/published/smoke"},
            "s3:bucket/published/smoke/job-1",
        ),
    ],
)
def test_smoke_output_is_redirected_below_the_scheme_smoke_root(requested, roots, expected) -> None:
    assert smoke_output(CheckpointRef(uri=requested), "job-1", roots) == CheckpointRef(uri=expected)


def test_smoke_output_rejects_a_scheme_without_a_smoke_root() -> None:
    with pytest.raises(PreflightError, match="no smoke output root for scheme s3"):
        smoke_output(CheckpointRef(uri="s3:bucket/published/x"), "job-1", {"local": "local:smoke"})


def test_smoke_of_a_split_keeps_an_eval_tail_lerobot_selects_and_no_test_episode() -> None:
    episodes = _episodes(*[("pick", 100)] * 20, *[("place", 100)] * 10)
    split = assign_split(episodes, SplitRequest(eval_fraction=0.2, test_fraction=0.1, seed=4))

    listed = smoke_episodes(episodes, minimum_per_task=2, frames_needed=1, split=split)

    tasks = {episode.index: episode.task for episode in episodes}
    held_out = lerobot_eval_tail(listed, tasks, split.eval_fraction)
    assert len(listed) == 4
    assert held_out and held_out <= set(split.eval)
    assert set(listed) - held_out <= set(split.train)
    assert not set(listed) & set(split.test)

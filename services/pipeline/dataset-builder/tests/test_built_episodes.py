from __future__ import annotations

import pytest

from models.episode_metadata import EpisodeMetadata
from services.built_episodes import manifest_episodes, source_episode_ids


def _episode(**overrides: object) -> EpisodeMetadata:
    defaults: dict[str, object] = {
        "episode_index": 0,
        "frame_count": 10,
        "duration_seconds": 0.5,
        "start_timestamp_ns": 0,
        "end_timestamp_ns": 1,
        "mcap_file": "/workspace/data/episode.mcap",
    }
    return EpisodeMetadata.model_validate(defaults | overrides)


def test_manifest_episodes_carry_index_task_and_length() -> None:
    [dataset_episode] = manifest_episodes([_episode(episode_index=2, frame_count=7, tasks=["pick"])])

    assert (dataset_episode.index, dataset_episode.task, dataset_episode.length) == (2, "pick", 7)


def test_manifest_episodes_default_to_an_empty_task_when_none_was_recorded() -> None:
    [dataset_episode] = manifest_episodes([_episode(tasks=None)])

    assert dataset_episode.task == ""


def test_source_episode_id_is_the_uuid_directory_a_discovered_episode_lives_under() -> None:
    episode = _episode(
        mcap_file="/workspace/data/processed_episodes/2026/09/30/11111111-1111-1111-1111-111111111111/mcap/mcap_0.mcap"
    )

    assert source_episode_ids([episode]) == ("11111111-1111-1111-1111-111111111111",)


def test_source_episode_id_falls_back_to_the_filename_stem_for_an_explicit_input_path() -> None:
    assert source_episode_ids([_episode(mcap_file="/workspace/data/single_episode.mcap")]) == ("single_episode",)


def test_source_episode_ids_keep_the_episode_order() -> None:
    episodes = [
        _episode(episode_index=0, mcap_file="/data/b.mcap"),
        _episode(episode_index=1, mcap_file="/data/a.mcap"),
    ]

    assert source_episode_ids(episodes) == ("b", "a")


def test_source_episode_id_is_refused_when_the_episode_has_no_recorded_mcap_file() -> None:
    with pytest.raises(ValueError, match="no recorded source mcap_file"):
        source_episode_ids([_episode(mcap_file=None)])

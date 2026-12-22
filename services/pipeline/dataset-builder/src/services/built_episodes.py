from __future__ import annotations

from collections.abc import Iterable
from pathlib import PurePath

from pipeline_artifacts.manifest import DatasetEpisode

from episode_extraction.recorded_episode import source_episode_id
from models.episode_metadata import EpisodeMetadata


def manifest_episodes(episodes: Iterable[EpisodeMetadata]) -> tuple[DatasetEpisode, ...]:
    """The manifest's episode list; an episode with no recorded task gets an empty one."""
    return tuple(
        DatasetEpisode(index=episode.episode_index, task=(episode.tasks or [""])[0], length=episode.frame_count)
        for episode in episodes
    )


def source_episode_ids(episodes: Iterable[EpisodeMetadata]) -> tuple[str, ...]:
    """The source MCAP episode each built episode came from, in build order."""
    return tuple(_source_episode_id(episode) for episode in episodes)


def _source_episode_id(episode: EpisodeMetadata) -> str:
    if episode.mcap_file is None:
        raise ValueError(f"episode {episode.episode_index} has no recorded source mcap_file")
    return source_episode_id(PurePath(episode.mcap_file))

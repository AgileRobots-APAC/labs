from dataclasses import dataclass

from pipeline_artifacts.manifest import DatasetFormat

from models.episode_metadata import EpisodeMetadata


@dataclass(frozen=True)
class BuildResult:
    """What a format builder reports about the dataset it wrote, for the manifest."""

    episode_metadata: tuple[EpisodeMetadata, ...]
    format: DatasetFormat
    # the writer's own layout version, e.g. LeRobot's codebase_version
    format_version: str

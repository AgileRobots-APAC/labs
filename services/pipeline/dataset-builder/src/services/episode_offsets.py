"""Cross-checks a lerobot v3.0 dataset's declared episode frame ranges against the frame indices in its data files."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from pipeline_artifacts.dataset_structure import DatasetInventory, EpisodeMeta, FrameRange, data_file_path

from services.violations import VIOLATION_LIMIT, first_violations

# dataset-relative data file path -> episode index -> the [start, end) of its global `index` column there
FrameRangeReader = Callable[[str], Mapping[int, FrameRange]]


def frame_range_violations(
    inventory: DatasetInventory, read_frame_ranges: FrameRangeReader, *, limit: int = VIOLATION_LIMIT
) -> list[str]:
    """The first `limit` episodes whose meta frame range differs from the `index` their data file holds for them.

    lerobot clamps frame lookups to the meta range but resolves them through the data files' global `index` column, so
    a disagreement (e.g. per-file ranges that all start at 0) makes eval raise KeyError on every episode but the first.
    The dataset's producer has to be fixed; this only refuses it early. Expects `dataset_violations` to have passed, so
    info.json has a `data_path` and every referenced data file exists.
    """
    by_file: dict[str, list[EpisodeMeta]] = {}
    for episode in inventory.episodes:
        if episode.frame_range is not None and episode.data_file is not None:
            by_file.setdefault(data_file_path(inventory.info or {}, episode.data_file), []).append(episode)
    violations = [
        violation
        for path, episodes in by_file.items()
        for violation in _file_violations(path, episodes, read_frame_ranges(path))
    ]
    return first_violations(violations, limit)


def _file_violations(path: str, episodes: list[EpisodeMeta], actual: Mapping[int, FrameRange]) -> list[str]:
    violations = []
    for episode in episodes:
        found = actual.get(episode.index)
        if found == episode.frame_range:
            continue
        declared = f"meta/episodes has frame range {episode.frame_range}"
        held = f"has {found}" if found is not None else "has no frames for it"
        violations.append(f"episode {episode.index}: {declared}, {path} {held}")
    return violations

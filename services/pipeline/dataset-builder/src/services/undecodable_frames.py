"""Names the episodes of a lerobot v3.0 dataset whose video frames do not decode."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from pipeline_artifacts.dataset_structure import DatasetInventory, TimeSpan, video_file_path

from services.violations import VIOLATION_LIMIT, first_violations

# dataset-relative video paths -> each one's presentation times, in seconds, of the frames that did not decode
UndecodableFrameReader = Callable[[Sequence[str]], Mapping[str, Sequence[float]]]


@dataclass(frozen=True)
class UndecodableFrames:
    """One episode's frames of one video file that do not decode."""

    video_file: str
    # None when the frames sit outside every episode's span of the file
    episode: int | None
    # within the episode, or within the file when no episode holds them
    frames: tuple[int, ...]

    def describe(self) -> str:
        """A violation line naming the episode, its frames and the file holding them."""
        frames = ", ".join(map(str, self.frames))
        if self.episode is None:
            return f"{self.video_file}: frames {frames} do not decode and belong to no episode"
        return f"episode {self.episode}: frames {frames} of {self.video_file} do not decode"


def undecodable_frame_violations(
    inventory: DatasetInventory, read: UndecodableFrameReader, *, limit: int = VIOLATION_LIMIT
) -> list[str]:
    """The first `limit` descriptions of `find_undecodable_frames`."""
    return first_violations([frames.describe() for frames in find_undecodable_frames(inventory, read)], limit)


def find_undecodable_frames(inventory: DatasetInventory, read: UndecodableFrameReader) -> list[UndecodableFrames]:
    """Every episode's frames, per video file, that `read` reports undecodable, in file then episode order.

    Expects `dataset_violations` to have passed, so info.json has `fps` and a `video_path` and every referenced video
    file exists.
    """
    info = inventory.info or {}
    fps = float(info["fps"])
    spans: dict[str, list[tuple[int, TimeSpan | None]]] = {}
    for episode in inventory.episodes:
        for key, location in episode.video_files.items():
            path = video_file_path(info, key, location)
            spans.setdefault(path, []).append((episode.index, episode.video_spans.get(key)))
    paths = sorted(spans)
    rejected = read(paths)

    found = []
    for path in paths:
        frames: dict[int | None, list[int]] = {}
        for timestamp in sorted(rejected.get(path, ())):
            owner, start = _owner(spans[path], timestamp)
            frames.setdefault(owner, []).append(round((timestamp - start) * fps))
        found += [UndecodableFrames(path, owner, tuple(indices)) for owner, indices in frames.items()]
    return found


def _owner(spans: list[tuple[int, TimeSpan | None]], timestamp: float) -> tuple[int | None, float]:
    # a span's bounds are sums of float durations, so they miss the frame grid by far less than half a frame
    for episode, span in spans:
        if span is not None and span[0] - 1e-6 <= timestamp < span[1] - 1e-6:
            return episode, span[0]
    return None, 0.0

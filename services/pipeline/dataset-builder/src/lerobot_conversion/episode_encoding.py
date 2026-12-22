"""Re-encodes an episode's camera video until every frame of it decodes; see `video_integrity` for why."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger

from lerobot_conversion.video_integrity import undecodable_frame_timestamps

ENCODE_ATTEMPTS = 3

# (video_key, episode_index) -> the encoded temporary video
EpisodeEncoder = Callable[[str, int], Path]
# (episode_index, video_key) -> the dir of the staged frames the encoder consumes
StagedFramesDir = Callable[[int, str], Path]


def install_verified_encoding(writer: Any, attempts: int = ENCODE_ATTEMPTS) -> None:  # noqa: ANN401 - lerobot is untyped
    """Route a lerobot `DatasetWriter`'s per-episode encoding through `VerifiedEpisodeEncoding`.

    lerobot 0.7.0's serial, unbatched `save_episode` encodes each camera through `_encode_temporary_episode_video`.
    """
    writer._encode_temporary_episode_video = VerifiedEpisodeEncoding(
        writer._encode_temporary_episode_video, writer._get_image_file_dir, attempts
    )


class VerifiedEpisodeEncoding:
    """An `EpisodeEncoder` re-encoding a camera's video while frames fail to decode."""

    def __init__(self, encode: EpisodeEncoder, frames_dir: StagedFramesDir, attempts: int) -> None:
        """Wrap `encode`, which deletes the frames under `frames_dir` it encodes, for up to `attempts` encodes."""
        self._encode = encode
        self._frames_dir = frames_dir
        self._attempts = attempts

    def __call__(self, video_key: str, episode_index: int) -> Path:
        """The temporary video of `video_key` for `episode_index`, every frame of which decodes."""
        frames = self._frames_dir(episode_index, video_key)
        # hard links keep the frames the encoder deletes for another attempt without copying them
        kept = frames.with_name(f"{frames.name}.kept")
        shutil.copytree(frames, kept, copy_function=os.link)
        try:
            for attempt in range(1, self._attempts + 1):
                video = self._encode(video_key, episode_index)
                undecodable = undecodable_frame_timestamps(video)
                if not undecodable:
                    return video
                logger.warning(
                    f"Episode {episode_index} {video_key}: {len(undecodable)} encoded frame(s) do not decode "
                    f"(attempt {attempt}/{self._attempts}), re-encoding"
                )
                # lerobot encodes into a fresh temporary directory per attempt
                shutil.rmtree(video.parent)
                if attempt < self._attempts:
                    shutil.copytree(kept, frames, copy_function=os.link)
            raise RuntimeError(
                f"Episode {episode_index} {video_key}: encoded frames still do not decode "
                f"after {self._attempts} attempts"
            )
        finally:
            shutil.rmtree(kept, ignore_errors=True)

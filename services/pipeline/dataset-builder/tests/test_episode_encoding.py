from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest
from av1_videos import write_av1_video

from lerobot_conversion.episode_encoding import install_verified_encoding
from lerobot_conversion.video_integrity import undecodable_frame_timestamps

CAMERA = "observation.images.wrist"
FRAMES = 4


class _Writer:
    """lerobot's DatasetWriter as far as per-episode encoding goes: it consumes the staged frames it encodes."""

    def __init__(self, root: Path, broken_attempts: int) -> None:
        self.root = root
        self.broken_attempts = broken_attempts
        self.staged_frames_seen: list[list[str]] = []

    def _get_image_file_dir(self, episode_index: int, image_key: str) -> Path:
        return self.root / "images" / image_key / f"episode-{episode_index:06d}"

    def _encode_temporary_episode_video(self, video_key: str, episode_index: int) -> Path:
        frames = self._get_image_file_dir(episode_index, video_key)
        self.staged_frames_seen.append(sorted(path.name for path in frames.iterdir()))
        broken = (1,) if len(self.staged_frames_seen) <= self.broken_attempts else ()
        video = write_av1_video(Path(tempfile.mkdtemp(dir=self.root)) / f"{video_key}.mp4", FRAMES, broken=broken)
        shutil.rmtree(frames)
        return video


def _stage_frames(writer: _Writer) -> Path:
    frames = writer._get_image_file_dir(0, CAMERA)
    frames.mkdir(parents=True)
    for index in range(FRAMES):
        (frames / f"frame-{index:06d}.png").write_bytes(b"png")
    return frames


def test_a_video_whose_frames_all_decode_is_encoded_once(tmp_path: Path) -> None:
    writer = _Writer(tmp_path, broken_attempts=0)
    frames = _stage_frames(writer)
    install_verified_encoding(writer)

    video = writer._encode_temporary_episode_video(CAMERA, 0)

    assert undecodable_frame_timestamps(video) == []
    assert len(writer.staged_frames_seen) == 1
    assert not frames.exists()
    assert not frames.with_name(f"{frames.name}.kept").exists()


def test_a_video_with_undecodable_frames_is_re_encoded_from_the_same_staged_frames(tmp_path: Path) -> None:
    writer = _Writer(tmp_path, broken_attempts=2)
    frames = _stage_frames(writer)
    install_verified_encoding(writer, attempts=3)

    video = writer._encode_temporary_episode_video(CAMERA, 0)

    assert undecodable_frame_timestamps(video) == []
    assert writer.staged_frames_seen == [[f"frame-{index:06d}.png" for index in range(FRAMES)]] * 3
    # only the accepted attempt's temporary directory is left for lerobot to concatenate and remove
    assert [path for path in tmp_path.iterdir() if path.name != "images"] == [video.parent]
    assert not frames.with_name(f"{frames.name}.kept").exists()


def test_a_video_still_undecodable_after_every_attempt_fails_the_episode(tmp_path: Path) -> None:
    writer = _Writer(tmp_path, broken_attempts=2)
    frames = _stage_frames(writer)
    install_verified_encoding(writer, attempts=2)

    with pytest.raises(RuntimeError, match=f"Episode 0 {CAMERA}: encoded frames still do not decode after 2 attempts"):
        writer._encode_temporary_episode_video(CAMERA, 0)

    assert [path.name for path in tmp_path.iterdir()] == ["images"]
    assert not frames.with_name(f"{frames.name}.kept").exists()

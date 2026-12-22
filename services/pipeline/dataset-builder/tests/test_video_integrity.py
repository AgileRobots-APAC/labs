from __future__ import annotations

from pathlib import Path

import pytest
from av1_videos import FPS, write_av1_video

from lerobot_conversion.video_integrity import local_undecodable_frames, undecodable_frame_timestamps

HEAD_FILE = "videos/observation.images.head/chunk-000/file-000.mp4"
WRIST_FILE = "videos/observation.images.wrist/chunk-000/file-000.mp4"


class TestUndecodableFrameTimestamps:
    def test_a_cleanly_encoded_video_has_none(self, tmp_path: Path) -> None:
        assert undecodable_frame_timestamps(write_av1_video(tmp_path / "clean.mp4", 10)) == []

    @pytest.mark.parametrize("broken", [(5,), (4, 5), (9,)])
    def test_the_broken_frames_are_found_by_their_presentation_time(
        self, tmp_path: Path, broken: tuple[int, ...]
    ) -> None:
        video = write_av1_video(tmp_path / "broken.mp4", 10, broken=broken)

        assert undecodable_frame_timestamps(video) == [index / FPS for index in broken]

    def test_a_file_that_is_no_video_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "file-000.mp4"
        path.write_bytes(b"mp4-bytes")

        with pytest.raises(ValueError, match="not a readable video"):
            undecodable_frame_timestamps(path)

    def test_the_local_reader_decodes_every_file_it_is_given(self, tmp_path: Path) -> None:
        write_av1_video(tmp_path / HEAD_FILE, 6)
        write_av1_video(tmp_path / WRIST_FILE, 6, broken=(2,))

        rejected = local_undecodable_frames(tmp_path)([HEAD_FILE, WRIST_FILE])

        assert rejected == {HEAD_FILE: [], WRIST_FILE: [2 / FPS]}

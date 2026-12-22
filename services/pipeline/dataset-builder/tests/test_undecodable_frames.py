from __future__ import annotations

from collections.abc import Mapping, Sequence

from pipeline_artifacts.dataset_structure import DatasetInventory, EpisodeMeta, TimeSpan

from services.undecodable_frames import UndecodableFrames, find_undecodable_frames, undecodable_frame_violations

HEAD, WRIST = "observation.images.head", "observation.images.wrist"
INFO = {"fps": 20, "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}
HEAD_FILE, WRIST_FILE = f"videos/{HEAD}/chunk-000/file-000.mp4", f"videos/{WRIST}/chunk-000/file-000.mp4"


class _Reader:
    def __init__(self, rejected: Mapping[str, Sequence[float]]) -> None:
        self.rejected = rejected
        self.read: list[Sequence[str]] = []

    def __call__(self, paths: Sequence[str]) -> Mapping[str, Sequence[float]]:
        self.read.append(paths)
        return {path: self.rejected.get(path, ()) for path in paths}


def _inventory(*spans: TimeSpan | None) -> DatasetInventory:
    """One episode per span, all packed into the same head and wrist files."""
    return DatasetInventory(
        episodes=tuple(
            EpisodeMeta(
                index=index,
                task="pick",
                length=1,
                video_files={HEAD: (0, 0), WRIST: (0, 0)},
                video_spans={} if span is None else {HEAD: span, WRIST: span},
            )
            for index, span in enumerate(spans)
        ),
        info=INFO,
    )


class TestFindUndecodableFrames:
    def test_a_dataset_whose_frames_all_decode_has_none(self) -> None:
        assert find_undecodable_frames(_inventory((0.0, 1.0)), _Reader({})) == []

    def test_each_video_file_is_read_once_however_many_episodes_share_it(self) -> None:
        reader = _Reader({})

        find_undecodable_frames(_inventory((0.0, 1.0), (1.0, 2.0)), reader)

        assert reader.read == [[HEAD_FILE, WRIST_FILE]]

    def test_frames_are_named_by_their_episode_and_index_within_it(self) -> None:
        # the second episode starts on a summed float duration, just short of the frame grid
        inventory = _inventory((0.0, 106.25), (106.24999999999999, 213.0))
        reader = _Reader({WRIST_FILE: [106.15, 106.2, 106.45]})

        assert find_undecodable_frames(inventory, reader) == [
            UndecodableFrames(WRIST_FILE, 0, (2123, 2124)),
            UndecodableFrames(WRIST_FILE, 1, (4,)),
        ]

    def test_frames_outside_every_episode_are_named_by_their_index_in_the_file(self) -> None:
        found = find_undecodable_frames(_inventory((0.0, 1.0)), _Reader({HEAD_FILE: [1.5]}))

        assert found == [UndecodableFrames(HEAD_FILE, None, (30,))]

    def test_frames_of_an_episode_without_time_spans_belong_to_no_episode(self) -> None:
        found = find_undecodable_frames(_inventory(None), _Reader({HEAD_FILE: [0.5]}))

        assert found == [UndecodableFrames(HEAD_FILE, None, (10,))]

    def test_descriptions_name_the_episode_frames_and_file(self) -> None:
        assert UndecodableFrames(WRIST_FILE, 54, (2123, 2124)).describe() == (
            f"episode 54: frames 2123, 2124 of {WRIST_FILE} do not decode"
        )
        assert UndecodableFrames(HEAD_FILE, None, (30,)).describe() == (
            f"{HEAD_FILE}: frames 30 do not decode and belong to no episode"
        )


class TestUndecodableFrameViolations:
    def test_a_dataset_whose_frames_all_decode_has_none(self) -> None:
        assert undecodable_frame_violations(_inventory((0.0, 1.0)), _Reader({})) == []

    def test_only_the_first_few_episodes_are_described(self) -> None:
        inventory = _inventory(*((float(index), float(index + 1)) for index in range(4)))
        reader = _Reader({HEAD_FILE: [0.0, 1.0, 2.0, 3.0]})

        assert undecodable_frame_violations(inventory, reader, limit=2) == [
            f"episode 0: frames 0 of {HEAD_FILE} do not decode",
            f"episode 1: frames 0 of {HEAD_FILE} do not decode",
            "... and 2 more",
        ]

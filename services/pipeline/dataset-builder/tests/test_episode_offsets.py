from __future__ import annotations

from collections.abc import Mapping

from pipeline_artifacts.dataset_structure import DatasetInventory, EpisodeMeta, FrameRange

from services.episode_offsets import frame_range_violations

INFO = {"data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"}
FILE_0, FILE_1 = "data/chunk-000/file-000.parquet", "data/chunk-000/file-001.parquet"
# episode 0 holds global frames [0, 3) in file 0, episode 1 holds [3, 5) in file 1
DATA_FILES: dict[str, dict[int, FrameRange]] = {FILE_0: {0: (0, 3)}, FILE_1: {1: (3, 5)}}


class _Reader:
    def __init__(self, files: Mapping[str, Mapping[int, FrameRange]]) -> None:
        self.files = files
        self.read: list[str] = []

    def __call__(self, path: str) -> Mapping[int, FrameRange]:
        self.read.append(path)
        return self.files[path]


def _inventory(*episodes: tuple[int, int, FrameRange | None]) -> DatasetInventory:
    return DatasetInventory(
        episodes=tuple(
            EpisodeMeta(index=index, task="pick", length=1, data_file=(0, file), frame_range=frame_range)
            for index, file, frame_range in episodes
        ),
        info=INFO,
    )


def test_offsets_matching_the_data_files_pass() -> None:
    inventory = _inventory((0, 0, (0, 3)), (1, 1, (3, 5)))

    assert frame_range_violations(inventory, _Reader(DATA_FILES)) == []


def test_per_file_offsets_that_disagree_with_the_data_files_are_reported() -> None:
    inventory = _inventory((0, 0, (0, 3)), (1, 1, (0, 2)))

    assert frame_range_violations(inventory, _Reader(DATA_FILES)) == [
        f"episode 1: meta/episodes has frame range (0, 2), {FILE_1} has (3, 5)"
    ]


def test_an_episode_its_data_file_has_no_frames_for_is_reported() -> None:
    inventory = _inventory((0, 0, (0, 3)), (1, 0, (3, 5)))

    assert frame_range_violations(inventory, _Reader(DATA_FILES)) == [
        f"episode 1: meta/episodes has frame range (3, 5), {FILE_0} has no frames for it"
    ]


def test_a_dataset_without_declared_offsets_reads_no_data_files() -> None:
    reader = _Reader(DATA_FILES)

    assert frame_range_violations(_inventory((0, 0, None), (1, 1, None)), reader) == []
    assert reader.read == []


def test_a_data_file_shared_by_several_episodes_is_read_once() -> None:
    reader = _Reader({FILE_0: {0: (0, 3), 1: (3, 5)}})

    frame_range_violations(_inventory((0, 0, (0, 3)), (1, 0, (3, 5))), reader)

    assert reader.read == [FILE_0]


def test_only_the_first_few_disagreeing_episodes_are_named() -> None:
    episodes = [(index, 0, (0, 1)) for index in range(8)]
    reader = _Reader({FILE_0: {index: (index, index + 1) for index in range(8)}})

    violations = frame_range_violations(_inventory(*episodes), reader, limit=3)

    assert [violation.split(":")[0] for violation in violations] == [
        "episode 1",
        "episode 2",
        "episode 3",
        "... and 4 more",
    ]

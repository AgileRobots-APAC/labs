import json
from pathlib import Path, PurePath

from episode_extraction.recorded_episode import read_review_label, source_episode_id


def _recorded_mcap(episodes_dir: Path, metadata: str | None) -> Path:
    mcap_file = episodes_dir / "episode-1" / "mcap" / "mcap_0.mcap"
    mcap_file.parent.mkdir(parents=True)
    if metadata is not None:
        (episodes_dir / "episode-1" / "episode_metadata.json").write_text(metadata)
    return mcap_file


def test_a_recorded_episode_is_identified_by_its_uuid_directory() -> None:
    assert source_episode_id(PurePath("/episodes/1111/mcap/mcap_0.mcap")) == "1111"


def test_an_explicit_input_is_identified_by_its_file_stem() -> None:
    assert source_episode_id(PurePath("/workspace/data/single_episode.mcap")) == "single_episode"


def test_the_review_label_is_read_from_the_episodes_metadata(tmp_path: Path) -> None:
    mcap_file = _recorded_mcap(tmp_path, json.dumps({"label": "REVIEW_SUCCESS"}))

    assert read_review_label(mcap_file) == "REVIEW_SUCCESS"


def test_an_unreviewed_episode_has_no_label(tmp_path: Path) -> None:
    assert read_review_label(_recorded_mcap(tmp_path, None)) is None


def test_unreadable_metadata_counts_as_unreviewed(tmp_path: Path) -> None:
    assert read_review_label(_recorded_mcap(tmp_path, "{not json")) is None


def test_an_explicit_input_never_borrows_a_label_from_its_grandparent(tmp_path: Path) -> None:
    (tmp_path / "episode_metadata.json").write_text(json.dumps({"label": "REVIEW_FAILED"}))
    (tmp_path / "inputs").mkdir()

    assert read_review_label(tmp_path / "inputs" / "single_episode.mcap") is None

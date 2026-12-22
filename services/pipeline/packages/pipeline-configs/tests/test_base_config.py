from pathlib import Path

from pipeline_configs.base_config import missing_base_config_files

FILES = ("config.json", "processor_config.json", "statistics.json")


def test_a_complete_base_config_dir_misses_nothing(tmp_path: Path) -> None:
    for name in FILES:
        (tmp_path / name).write_text("{}")

    assert missing_base_config_files(tmp_path, FILES) == []


def test_missing_files_are_named_in_bundle_order(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "statistics.json").mkdir()  # a dir by that name is not the file

    assert missing_base_config_files(tmp_path, FILES) == ["processor_config.json", "statistics.json"]

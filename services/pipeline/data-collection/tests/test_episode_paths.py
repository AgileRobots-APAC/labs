from pathlib import Path

import pytest

import dependencies
from configs.data_collection import DataCollectionConfig


@pytest.mark.parametrize("kind", ["raw", "processed"])
def test_episode_repository_uses_configured_path(monkeypatch, tmp_path: Path, kind: str) -> None:
    config = DataCollectionConfig(
        raw_data_path=str(tmp_path / "raw"),
        processed_data_path=str(tmp_path / "processed"),
    )
    monkeypatch.setattr(dependencies, "load_data_collection_config", lambda: config)

    repo = getattr(dependencies, f"get_{kind}_episode_repo")()

    assert repo.base_path == tmp_path / kind
    assert repo.base_path.is_dir()


def test_episode_paths_can_be_loaded_from_yaml(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yml"
    config_file.write_text("data_collection:\n  raw_data_path: ./raw\n  processed_data_path: ./processed\n")

    config = DataCollectionConfig.from_yaml(config_file)

    assert config.raw_data_path == "./raw"
    assert config.processed_data_path == "./processed"

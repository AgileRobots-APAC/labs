from pathlib import Path

import pytest

from training.adapters.operator_token import load_operator_token


def _token_file(directory: Path, content: str, mode: int = 0o600) -> Path:
    token_file = directory / "token"
    token_file.write_text(content)
    token_file.chmod(mode)
    return token_file


def test_service_requires_an_operator_token() -> None:
    with pytest.raises(ValueError, match="TRAINING_OPERATOR_TOKEN_FILE"):
        load_operator_token({}, required=True)

    assert load_operator_token({}, required=False) is None


def test_operator_token_loads_from_a_restricted_file(tmp_path: Path) -> None:
    token_file = _token_file(tmp_path, "file-token\n")

    assert load_operator_token({"TRAINING_OPERATOR_TOKEN_FILE": str(token_file)}, required=True) == "file-token"


def test_operator_token_rejects_an_empty_file(tmp_path: Path) -> None:
    token_file = _token_file(tmp_path, "\n")

    with pytest.raises(ValueError, match="is empty"):
        load_operator_token({"TRAINING_OPERATOR_TOKEN_FILE": str(token_file)}, required=False)


def test_operator_token_rejects_group_or_world_readable_file(tmp_path: Path) -> None:
    token_file = _token_file(tmp_path, "token", mode=0o644)

    with pytest.raises(ValueError, match="must not be accessible"):
        load_operator_token({"TRAINING_OPERATOR_TOKEN_FILE": str(token_file)}, required=True)


def test_operator_token_names_a_directory_left_at_the_path_by_docker(tmp_path: Path) -> None:
    directory = tmp_path / "token"
    directory.mkdir(mode=0o700)

    with pytest.raises(ValueError, match="is a directory"):
        load_operator_token({"TRAINING_OPERATOR_TOKEN_FILE": str(directory)}, required=True)

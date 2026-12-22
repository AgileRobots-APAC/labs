from pathlib import PurePosixPath

import pytest

from training.adapters.local_paths import parse_local_uri


def test_local_uri_parser_returns_only_a_safe_relative_path() -> None:
    assert parse_local_uri("local:models/gr00t") == PurePosixPath("models/gr00t")


@pytest.mark.parametrize(
    "uri",
    [
        "s3:models/gr00t",
        "local:",
        "local:/models/gr00t",
        "local:../models/gr00t",
        "local:models/../../gr00t",
    ],
)
def test_local_uri_parser_rejects_non_local_or_escaping_references(uri: str) -> None:
    with pytest.raises(ValueError, match="invalid local URI"):
        parse_local_uri(uri)

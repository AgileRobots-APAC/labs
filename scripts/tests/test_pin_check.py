from pathlib import Path

import pytest
from pin_check import is_single_pin, pinned_versions

LOCK = """
version = 1

[[package]]
name = "lerobot"
version = "0.6.1"

[[package]]
name = "lerobot-extras"
version = "9.9.9"
"""


def test_a_lock_yields_the_version_it_locks_for_that_exact_package(
    tmp_path: Path,
) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text(LOCK)

    assert pinned_versions(lock, "lerobot") == {"0.6.1"}


def test_a_source_other_than_a_lock_is_rejected(tmp_path: Path) -> None:
    dockerfile = tmp_path / "trainer.dockerfile"
    dockerfile.write_text('RUN uv pip install "lerobot[training]==0.6.1"\n')

    with pytest.raises(ValueError, match="trainer.dockerfile"):
        pinned_versions(dockerfile, "lerobot")


def test_one_version_in_every_source_is_a_single_pin() -> None:
    assert is_single_pin({"a/uv.lock": {"0.6.1"}, "b/uv.lock": {"0.6.1"}})


def test_differing_versions_are_not_a_single_pin() -> None:
    assert not is_single_pin({"a/uv.lock": {"0.6.1"}, "b/uv.lock": {"0.6.0"}})


def test_a_source_missing_the_package_is_not_a_single_pin() -> None:
    assert not is_single_pin({"a/uv.lock": {"0.6.1"}, "b/uv.lock": set()})

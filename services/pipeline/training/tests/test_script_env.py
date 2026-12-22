from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

HELPER = Path(__file__).resolve().parents[1] / "scripts" / "source-env.sh"
BASH = shutil.which("bash") or "/bin/bash"


def load(tmp_path: Path, dotenv: str, exported: dict[str, str], names: tuple[str, ...]) -> list[str]:
    env_file = tmp_path / ".env"
    env_file.write_text(dotenv)
    prints = " ".join(f'"${{{name}-unset}}"' for name in names)
    script = f'set -euo pipefail; source "{HELPER}"; source_env_keeping_exports "{env_file}"; printf "%s\\0" {prints}'
    result = subprocess.run(
        [BASH, "-c", script],
        env={"PATH": os.environ["PATH"], **exported},
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.split("\0")[:-1]


def test_caller_exports_win_over_the_shared_env_file(tmp_path: Path) -> None:
    dotenv = "DATASET_DIR=/home/teammate/data\nDATASET_BUCKET=shared-bucket\n"

    values = load(tmp_path, dotenv, {"DATASET_DIR": "/home/me/data"}, ("DATASET_DIR", "DATASET_BUCKET"))

    assert values == ["/home/me/data", "shared-bucket"]


def test_an_exported_value_with_spaces_and_newlines_survives(tmp_path: Path) -> None:
    value = "two words\nsecond line"

    assert load(tmp_path, "NOTE=from-env-file\n", {"NOTE": value}, ("NOTE",)) == [value]


def test_the_env_file_still_sees_and_fills_what_the_caller_left_unset(tmp_path: Path) -> None:
    dotenv = 'DATASET_PREFIX="${DATASET_PREFIX:-datasets}"\nREF="$DATASET_BUCKET/$DATASET_PREFIX"\n'

    values = load(tmp_path, dotenv, {"DATASET_BUCKET": "mine"}, ("DATASET_PREFIX", "REF"))

    assert values == ["datasets", "mine/datasets"]

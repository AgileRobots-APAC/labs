from __future__ import annotations

import stat
from collections.abc import Mapping
from pathlib import Path


def load_operator_token(environment: Mapping[str, str], *, required: bool) -> str | None:
    token_file = environment.get("TRAINING_OPERATOR_TOKEN_FILE")
    if not token_file:
        if required:
            # Loopback still admits every local process, so the API never runs open
            raise ValueError("set TRAINING_OPERATOR_TOKEN_FILE")
        return None
    path = Path(token_file)
    if path.is_dir():
        raise ValueError(f"operator token file {path} is a directory; remove it and run task start again")
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise ValueError(f"operator token file {path} must not be accessible by group or others")
    token = path.read_text().strip()
    if not token:
        raise ValueError(f"operator token file {path} is empty")
    return token

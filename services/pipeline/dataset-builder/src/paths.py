"""Shared filesystem roots for the CLI entry points."""

import os
from pathlib import Path

# the only place a dataset is written; overridable for runs outside the container
DATASETS_ROOT = Path(os.environ.get("DATASETS_ROOT", "/workspace/data/datasets"))

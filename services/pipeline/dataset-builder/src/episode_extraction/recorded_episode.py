"""A processed episode's id and review label, read from its `<uuid>/mcap/<file>.mcap` layout."""

import json
from pathlib import Path, PurePath

from loguru import logger


def source_episode_id(mcap_file: PurePath) -> str:
    """The `<uuid>` in `.../<uuid>/mcap/<file>.mcap`, or the file stem for an explicit `--input` path."""
    return mcap_file.parent.parent.name if _is_recorded(mcap_file) else mcap_file.stem


def read_review_label(mcap_file: Path) -> str | None:
    """The operator's review label, or None for an unreviewed episode or an explicit `--input` path."""
    if not _is_recorded(mcap_file):
        return None
    metadata_path = mcap_file.parent.parent / "episode_metadata.json"
    if not metadata_path.exists():
        return None
    try:
        label = json.loads(metadata_path.read_text()).get("label")
    except (OSError, ValueError, AttributeError):
        logger.warning(f"Could not read {metadata_path}")
        return None
    return label if isinstance(label, str) else None


def _is_recorded(mcap_file: PurePath) -> bool:
    return mcap_file.parent.name == "mcap"

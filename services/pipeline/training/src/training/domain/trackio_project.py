"""Trackio's project-name rules, checked at submission so a bad name never reaches a GPU."""

from __future__ import annotations

import re

# trackio 0.46.0 utils.canonical_project_name drops anything else, so two spellings would share one database
_STORED_AS_GIVEN = re.compile(r"[A-Za-z0-9_-]+")
# trackio 0.46.0 SQLiteStorage.validate_project_name, which trackio.init raises from
_RESERVED_PREFIX = "registry-"
_RESERVED_SUFFIXES = (
    "_system",
    "_configs",
    "_traces",
    "_artifacts",
    "_artifact_versions",
    "_artifact_aliases",
    "_run_artifact_links",
    "_external_run_artifact_links",
)


def trackio_project(project: str) -> str:
    """Return the project unchanged, or raise ValueError if Trackio would rename or refuse it."""
    if not _STORED_AS_GIVEN.fullmatch(project):
        raise ValueError(f"tracking project {project!r} may use only letters, digits, '-' and '_'")
    if project.startswith(_RESERVED_PREFIX) or project.endswith(_RESERVED_SUFFIXES):
        raise ValueError(
            f"tracking project {project!r} is reserved by Trackio: it may not start with "
            f"{_RESERVED_PREFIX!r} or end with any of {', '.join(_RESERVED_SUFFIXES)}"
        )
    return project

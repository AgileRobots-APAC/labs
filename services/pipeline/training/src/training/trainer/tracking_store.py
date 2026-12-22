"""Staged copies of the trainer's local Trackio store, kept beside its checkpoints."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from pathlib import Path

# Trackio keeps one SQLite database per project at the top of TRACKIO_DIR
TRACKING_DATABASES = "*.db"
STAGED_TRACKING_STORE = "trackio"
_LOGGER = logging.getLogger(__name__)


def snapshot_tracking_store(store: Path, staged: Path) -> bool:
    """Replace the staged copy of each project database, returning whether any was staged."""
    databases = sorted(store.glob(TRACKING_DATABASES)) if store.is_dir() else []
    staged_any = False
    for database in databases:
        if _back_up_or_warn(database, staged / database.name):
            staged_any = True
    return staged_any


def seed_tracking_store(staged: Path, store: Path, resume_step: int | None) -> None:
    """Leave the store holding the curve up to the resumed checkpoint, so a retry neither repeats nor forks it."""
    if resume_step is None:
        # A fresh start reuses the job's run name, so a stale database would show a second run beside it
        _remove_databases(store)
        return
    for database in sorted(staged.glob(TRACKING_DATABASES)) if staged.is_dir() else []:
        # A store that outlived the attempt, as on a reused Batch instance, is newer than its staged copy
        if not (store / database.name).exists():
            _back_up_or_warn(database, store / database.name)
    for database in sorted(store.glob(TRACKING_DATABASES)) if store.is_dir() else []:
        _truncate_or_warn(database, resume_step)


def _back_up_or_warn(database: Path, destination: Path) -> bool:
    # Tracking is secondary to training, so a bad database is reported and skipped rather than fatal
    try:
        _back_up(database, destination)
    except (sqlite3.Error, OSError):
        _LOGGER.warning("Could not copy Trackio database %s to %s", database, destination, exc_info=True)
        return False
    return True


def _truncate_or_warn(database: Path, resume_step: int) -> None:
    # Trackio 0.46 does not key metrics by step, so replayed steps would be stored twice; the store is job-scoped
    try:
        with closing(sqlite3.connect(database, timeout=30)) as connection, connection:
            connection.execute("DELETE FROM metrics WHERE step > ?", (resume_step,))
    except sqlite3.Error:
        _LOGGER.warning("Could not drop Trackio steps past %d from %s", resume_step, database, exc_info=True)


def _remove_databases(store: Path) -> None:
    for database in sorted(store.glob(TRACKING_DATABASES)) if store.is_dir() else []:
        for path in (database, *(database.with_name(f"{database.name}{suffix}") for suffix in ("-wal", "-shm"))):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                _LOGGER.warning("Could not remove stale Trackio file %s", path, exc_info=True)


def _back_up(database: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f"{destination.name}.partial")
    partial.unlink(missing_ok=True)
    try:
        # The backup API reads committed rows still in the -wal file, which a file copy would miss
        with closing(sqlite3.connect(database, timeout=30)) as source, closing(sqlite3.connect(partial)) as target:
            source.backup(target)
    except sqlite3.Error:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(destination)

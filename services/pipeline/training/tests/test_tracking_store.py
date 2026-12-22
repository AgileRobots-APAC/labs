from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from training.trainer.tracking_store import seed_tracking_store, snapshot_tracking_store


@contextmanager
def open_writer(store: Path, project: str = "labs-training") -> Iterator[sqlite3.Connection]:
    store.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(store / f"{project}.db")) as writer:
        # Committed rows stay in the -wal file until checkpointed, as while Trackio is still logging
        writer.execute("PRAGMA journal_mode = WAL")
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        writer.execute("CREATE TABLE metrics (step INTEGER)")
        writer.commit()
        yield writer


def log_steps(writer: sqlite3.Connection, *steps: int) -> None:
    writer.executemany("INSERT INTO metrics VALUES (?)", [(step,) for step in steps])
    writer.commit()


def logged_steps(database: Path) -> list[int]:
    with closing(sqlite3.connect(database)) as reader:
        return [step for (step,) in reader.execute("SELECT step FROM metrics ORDER BY step")]


def test_a_snapshot_holds_the_rows_a_live_writer_has_committed_but_not_checkpointed(tmp_path) -> None:
    store, staged = tmp_path / "trackio", tmp_path / "run" / "trackio"
    with open_writer(store) as writer:
        log_steps(writer, 10, 20)

        assert snapshot_tracking_store(store, staged)

        assert logged_steps(staged / "labs-training.db") == [10, 20]


def test_a_snapshot_stages_only_the_project_databases(tmp_path) -> None:
    store, staged = tmp_path / "trackio", tmp_path / "run" / "trackio"
    with open_writer(store) as writer:
        log_steps(writer, 10)
        (store / "labs-training.lock").touch()
        (store / "media").mkdir()

        snapshot_tracking_store(store, staged)

    assert sorted(path.name for path in staged.iterdir()) == ["labs-training.db"]


def test_a_later_snapshot_replaces_the_staged_copy(tmp_path) -> None:
    store, staged = tmp_path / "trackio", tmp_path / "run" / "trackio"
    with open_writer(store) as writer:
        log_steps(writer, 10)
        snapshot_tracking_store(store, staged)
        log_steps(writer, 20)

        snapshot_tracking_store(store, staged)

    assert logged_steps(staged / "labs-training.db") == [10, 20]


def test_a_store_trackio_never_created_stages_nothing(tmp_path) -> None:
    staged = tmp_path / "run" / "trackio"

    assert not snapshot_tracking_store(tmp_path / "trackio", staged)
    assert not staged.exists()


def test_a_corrupt_database_is_reported_without_staging_it(tmp_path) -> None:
    store, staged = tmp_path / "trackio", tmp_path / "run" / "trackio"
    store.mkdir()
    (store / "labs-training.db").write_bytes(b"not a database" * 100)

    assert not snapshot_tracking_store(store, staged)
    assert not (staged / "labs-training.db").exists()


def test_seeding_restores_a_staged_database_the_store_lacks_up_to_the_resumed_step(tmp_path) -> None:
    store, staged = tmp_path / "trackio", tmp_path / "run" / "trackio"
    with open_writer(tmp_path / "earlier") as writer:
        log_steps(writer, 10, 20, 30)
        snapshot_tracking_store(tmp_path / "earlier", staged)

    seed_tracking_store(staged, store, resume_step=20)

    assert logged_steps(store / "labs-training.db") == [10, 20]


def test_seeding_keeps_a_store_database_that_outlived_the_attempt_up_to_the_resumed_step(tmp_path) -> None:
    store, staged = tmp_path / "trackio", tmp_path / "run" / "trackio"
    with open_writer(store) as writer:
        log_steps(writer, 10)
        snapshot_tracking_store(store, staged)
        log_steps(writer, 20, 30)

    seed_tracking_store(staged, store, resume_step=20)

    assert logged_steps(store / "labs-training.db") == [10, 20]


def test_a_fresh_start_seeds_nothing_and_drops_a_database_left_by_an_earlier_attempt(tmp_path) -> None:
    store, staged = tmp_path / "trackio", tmp_path / "run" / "trackio"
    with open_writer(store) as writer:
        log_steps(writer, 10)
        snapshot_tracking_store(store, staged)

    seed_tracking_store(staged, store, resume_step=None)

    assert list(store.iterdir()) == []


def test_seeding_skips_a_corrupt_staged_database_so_training_still_starts(tmp_path) -> None:
    staged = tmp_path / "run" / "trackio"
    staged.mkdir(parents=True)
    (staged / "labs-training.db").write_bytes(b"not a database" * 100)

    seed_tracking_store(staged, tmp_path / "trackio", resume_step=10)

    assert not (tmp_path / "trackio" / "labs-training.db").exists()


def test_seeding_without_a_staged_store_creates_nothing(tmp_path) -> None:
    seed_tracking_store(tmp_path / "run" / "trackio", tmp_path / "trackio", resume_step=10)

    assert not (tmp_path / "trackio").exists()


def test_a_snapshot_the_filesystem_refuses_is_reported_so_training_continues(tmp_path) -> None:
    store, staged = tmp_path / "trackio", tmp_path / "run" / "trackio"
    staged.parent.mkdir()
    staged.touch()
    with open_writer(store) as writer:
        log_steps(writer, 10)

        assert not snapshot_tracking_store(store, staged)

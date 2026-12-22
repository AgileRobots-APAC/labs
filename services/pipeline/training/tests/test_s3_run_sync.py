from __future__ import annotations

from pathlib import Path

from training.trainer.s3_run_sync import S3RunSync


class FakeS3Client:
    def __init__(self, objects: dict[str, bytes] | None = None) -> None:
        self.objects = objects or {}
        self.upload_order: list[str] = []

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        prefix = str(kwargs["Prefix"])
        return {"Contents": [{"Key": key} for key in self.objects if key.startswith(prefix)]}

    def download_file(self, bucket: str, key: str, destination: str) -> None:
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.objects[key])

    def upload_file(self, source: str, bucket: str, key: str) -> None:
        self.objects[key] = Path(source).read_bytes()
        self.upload_order.append(key)


class PaginatedS3Client(FakeS3Client):
    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        if kwargs.get("ContinuationToken") is None:
            return {
                "Contents": [{"Key": "runs/job/checkpoints/10/weights.bin"}],
                "NextContinuationToken": "page-2",
            }
        return {"Contents": [{"Key": "runs/job/checkpoints/10/.checkpoint_complete"}]}


def test_restore_downloads_only_remotely_committed_checkpoints(tmp_path: Path) -> None:
    client = FakeS3Client(
        {
            "runs/job/checkpoints/10/weights.bin": b"ten",
            "runs/job/checkpoints/10/.checkpoint_complete": b"",
            "runs/job/checkpoints/20/weights.bin": b"partial",
        }
    )
    run = tmp_path / "run"

    S3RunSync(client, "s3:bucket/runs/job").restore(run)

    assert (run / "checkpoints/10/weights.bin").read_bytes() == b"ten"
    assert (run / "checkpoints/10/.checkpoint_complete").is_file()
    assert not (run / "checkpoints/20").exists()


def test_restore_discovers_committed_checkpoints_across_pages(tmp_path: Path) -> None:
    client = PaginatedS3Client(
        {
            "runs/job/checkpoints/10/weights.bin": b"ten",
            "runs/job/checkpoints/10/.checkpoint_complete": b"",
        }
    )

    run = tmp_path / "run"
    S3RunSync(client, "s3:bucket/runs/job").restore(run)

    assert (run / "checkpoints/10/weights.bin").read_bytes() == b"ten"


def test_sync_uploads_checkpoint_markers_and_run_completion_last(tmp_path: Path) -> None:
    run = tmp_path / "run"
    checkpoint = run / "checkpoints/10"
    checkpoint.mkdir(parents=True)
    (checkpoint / "weights.bin").write_bytes(b"weights")
    (checkpoint / ".checkpoint_complete").touch()
    (run / "measurements.json").write_text("{}")
    (run / ".run_complete").touch()
    client = FakeS3Client()
    sync = S3RunSync(client, "s3:bucket/runs/job")

    sync.upload(run, complete=True)

    assert client.upload_order.index("runs/job/checkpoints/10/weights.bin") < client.upload_order.index(
        "runs/job/checkpoints/10/.checkpoint_complete"
    )
    assert client.upload_order[-1] == "runs/job/.run_complete"


def test_periodic_sync_never_uploads_run_completion(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / ".run_complete").touch()
    client = FakeS3Client()

    S3RunSync(client, "s3:bucket/runs/job").upload(run, complete=False)

    assert "runs/job/.run_complete" not in client.upload_order


def test_already_synced_checkpoint_is_not_reuploaded_on_later_polls(tmp_path: Path) -> None:
    run = tmp_path / "run"
    checkpoint = run / "checkpoints/10"
    checkpoint.mkdir(parents=True)
    (checkpoint / "weights.bin").write_bytes(b"weights")
    (checkpoint / ".checkpoint_complete").touch()
    client = FakeS3Client()
    sync = S3RunSync(client, "s3:bucket/runs/job")

    sync.upload(run, complete=False)
    first_upload_order = list(client.upload_order)
    sync.upload(run, complete=False)

    assert client.upload_order == first_upload_order


def test_checkpoint_restored_from_s3_is_not_reuploaded(tmp_path: Path) -> None:
    client = FakeS3Client(
        {
            "runs/job/checkpoints/10/weights.bin": b"ten",
            "runs/job/checkpoints/10/.checkpoint_complete": b"",
        }
    )
    run = tmp_path / "run"
    sync = S3RunSync(client, "s3:bucket/runs/job")
    sync.restore(run)

    sync.upload(run, complete=False)

    assert client.upload_order == []


def test_upload_carries_a_launch_failure_reason_to_the_service(tmp_path: Path) -> None:
    client = FakeS3Client()
    run = tmp_path / "run"
    run.mkdir()
    (run / "failure_reason.txt").write_text("dataset_integrity: meta/info.json")

    S3RunSync(client, "s3:bucket/runs/job").upload(run, complete=False)

    assert client.objects["runs/job/failure_reason.txt"] == b"dataset_integrity: meta/info.json"


def stage_tracking_database(run: Path, content: bytes) -> None:
    staged = run / "trackio"
    staged.mkdir(parents=True, exist_ok=True)
    # Replaced whole, as each snapshot is
    (staged / "labs-training.db.partial").write_bytes(content)
    (staged / "labs-training.db.partial").replace(staged / "labs-training.db")


def test_the_staged_tracking_store_is_uploaded_again_only_once_a_new_snapshot_replaces_it(tmp_path: Path) -> None:
    run = tmp_path / "run"
    client = FakeS3Client()
    sync = S3RunSync(client, "s3:bucket/runs/job")
    stage_tracking_database(run, b"step 10")

    sync.upload(run, complete=False)
    sync.upload(run, complete=False)
    stage_tracking_database(run, b"steps 10, 20")
    sync.upload(run, complete=False)

    assert client.upload_order == ["runs/job/trackio/labs-training.db"] * 2
    assert client.objects["runs/job/trackio/labs-training.db"] == b"steps 10, 20"


def test_the_tracking_store_is_uploaded_before_the_checkpoint_it_covers(tmp_path: Path) -> None:
    run = tmp_path / "run"
    checkpoint = run / "checkpoints/10"
    checkpoint.mkdir(parents=True)
    (checkpoint / "weights.bin").write_bytes(b"weights")
    (checkpoint / ".checkpoint_complete").touch()
    stage_tracking_database(run, b"step 10")
    client = FakeS3Client()

    S3RunSync(client, "s3:bucket/runs/job").upload(run, complete=False)

    assert client.upload_order[0] == "runs/job/trackio/labs-training.db"


def test_an_unfinished_tracking_snapshot_is_never_uploaded(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / "trackio").mkdir(parents=True)
    (run / "trackio" / "labs-training.db.partial").write_bytes(b"torn")
    client = FakeS3Client()

    S3RunSync(client, "s3:bucket/runs/job").upload(run, complete=False)

    assert client.upload_order == []


def test_restore_brings_back_the_staged_tracking_store_without_reuploading_it(tmp_path: Path) -> None:
    client = FakeS3Client({"runs/job/trackio/labs-training.db": b"step 10"})
    run = tmp_path / "run"
    sync = S3RunSync(client, "s3:bucket/runs/job")

    sync.restore(run)
    sync.upload(run, complete=False)

    assert (run / "trackio" / "labs-training.db").read_bytes() == b"step 10"
    assert client.upload_order == []

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from lerobot_fixture import HYPERPARAMS
from pipeline_artifacts.manifest import manifest_digest, parse_manifest
from publication_fixture import AbandonPublication, RecordingProgress, checkpoint_manifest_of, inventory_of

from training.adapters.local_artifacts import LocalArtifactStore
from training.application.errors import PublicationDestinationOwned
from training.domain.models import JobSpec, PublishedCheckpointRef


def make_spec() -> JobSpec:
    return JobSpec.model_validate(
        {
            "job_id": "job-01k4x4jj6f6n1w40e3y4gg7v9d",
            "recipe_id": "gr00t",
            "backend": "local",
            "dataset": {"type": "stored", "uri": "local:test-dataset", "manifest_digest": "sha256:" + "d" * 64},
            "policy_interface_digest": "sha256:" + "e" * 64,
            "output": {"uri": "local:final"},
            "hyperparams": HYPERPARAMS,
            "contract": {
                "content": {},
                "digest": "sha256:44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
            },
            "image_digest": "sha256:gr00t",
            "trainer_version": "lerobot==0.7.0",
        }
    )


WEIGHTS = {"weights.safetensors": b"10", "config.json": b"{}"}
OTHER_JOB = "job-02k4x4jj6f6n1w40e3y4gg7v9d"


def write_checkpoint(
    root: Path, job_id: str, step: str, committed: bool = True, files: dict[str, bytes] | None = None
) -> Path:
    files = WEIGHTS if files is None else files
    checkpoint = root / ".training" / "runs" / job_id / "checkpoints" / step
    checkpoint.mkdir(parents=True)
    for path, content in files.items():
        (checkpoint / path).write_bytes(content)
    if committed:
        (checkpoint / ".checkpoint_files.json").write_bytes(inventory_of(files))
        (checkpoint / ".checkpoint_complete").touch()
    return checkpoint


def publish(root: Path, spec: JobSpec, progress: RecordingProgress | None = None) -> PublishedCheckpointRef:
    """Publishes the job's step 10, committing a WEIGHTS checkpoint first unless the test wrote its own"""
    store = LocalArtifactStore(root)
    if not store.committed_checkpoints(spec):
        write_checkpoint(root, spec.job_id, "10")
    [checkpoint] = store.committed_checkpoints(spec)
    manifest = checkpoint_manifest_of(spec.job_id, WEIGHTS)
    return store.publish_checkpoint(spec, checkpoint, manifest, progress or RecordingProgress())


def test_committed_checkpoints_ignore_partial_and_non_numeric_directories(tmp_path) -> None:
    spec = make_spec()
    write_checkpoint(tmp_path, spec.job_id, "10")
    write_checkpoint(tmp_path, spec.job_id, "20", committed=False)
    write_checkpoint(tmp_path, spec.job_id, "last")

    checkpoints = LocalArtifactStore(tmp_path).committed_checkpoints(spec)

    assert [checkpoint.step for checkpoint in checkpoints] == [10]


def test_run_complete_is_independent_from_committed_checkpoints(tmp_path) -> None:
    spec = make_spec()
    write_checkpoint(tmp_path, spec.job_id, "10")
    store = LocalArtifactStore(tmp_path)

    assert store.run_complete(spec) is False
    (tmp_path / ".training" / "runs" / spec.job_id / ".run_complete").touch()
    assert store.run_complete(spec) is True


def test_checkpoint_files_come_from_the_inventory_the_trainer_committed(tmp_path) -> None:
    spec = make_spec()
    write_checkpoint(tmp_path, spec.job_id, "10")
    store = LocalArtifactStore(tmp_path)

    files = store.checkpoint_files(spec, store.committed_checkpoints(spec)[0])

    assert files == checkpoint_manifest_of(spec.job_id, WEIGHTS).files


def test_checkpoint_files_refuse_a_checkpoint_committed_without_an_inventory(tmp_path) -> None:
    spec = make_spec()
    checkpoint = write_checkpoint(tmp_path, spec.job_id, "10")
    (checkpoint / ".checkpoint_files.json").unlink()
    store = LocalArtifactStore(tmp_path)

    with pytest.raises(FileNotFoundError, match=r"no \.checkpoint_files\.json"):
        store.checkpoint_files(spec, store.committed_checkpoints(spec)[0])


def test_checkpoint_files_refuse_a_payload_that_drifted_from_its_inventory(tmp_path) -> None:
    spec = make_spec()
    checkpoint = write_checkpoint(tmp_path, spec.job_id, "10")
    (checkpoint / "config.json").write_bytes(b"{ }")
    (checkpoint / "extra.bin").write_bytes(b"x")
    store = LocalArtifactStore(tmp_path)

    with pytest.raises(ValueError, match=r"config\.json: manifest size 2, found 3; extra\.bin: not in the inventory"):
        store.checkpoint_files(spec, store.committed_checkpoints(spec)[0])


def test_publish_copies_the_manifested_payload_with_its_manifest_and_marks_completion(tmp_path) -> None:
    spec = make_spec()
    source = write_checkpoint(tmp_path, spec.job_id, "10")

    publish(tmp_path, spec)

    final = tmp_path / "gr00t" / "final"
    assert sorted(path.name for path in final.iterdir()) == [
        ".labs-manifest.json",
        ".publication_complete",
        "config.json",
        "weights.safetensors",
    ]
    assert parse_manifest((final / ".labs-manifest.json").read_bytes()) == checkpoint_manifest_of(spec.job_id, WEIGHTS)
    assert source.is_dir()


def test_publish_retry_by_the_same_manifest_keeps_the_completed_destination_unchanged(tmp_path) -> None:
    spec = make_spec()
    publish(tmp_path, spec)
    final = tmp_path / "gr00t" / "final"
    (final / "weights.safetensors").write_text("published")

    publish(tmp_path, spec)

    assert (final / "weights.safetensors").read_text() == "published"


def test_publish_and_its_retry_return_the_output_pinned_by_the_manifest_at_the_destination(tmp_path) -> None:
    spec = make_spec()
    pinned = PublishedCheckpointRef(
        uri="local:final", manifest_digest=manifest_digest(checkpoint_manifest_of(spec.job_id, WEIGHTS))
    )

    assert publish(tmp_path, spec) == pinned
    assert publish(tmp_path, spec) == pinned


def test_a_destination_claimed_by_another_job_is_refused_naming_the_owner(tmp_path) -> None:
    first = make_spec()
    publish(tmp_path, first)
    second = first.model_copy(update={"job_id": OTHER_JOB})
    write_checkpoint(tmp_path, second.job_id, "10", files={"weights.safetensors": b"20"})

    with pytest.raises(PublicationDestinationOwned, match=f"destination owned by {first.job_id}"):
        publish(tmp_path, second)

    assert (tmp_path / "gr00t" / "final" / "weights.safetensors").read_text() == "10"


def test_two_jobs_racing_for_one_output_publish_exactly_once(tmp_path) -> None:
    specs = [make_spec(), make_spec().model_copy(update={"job_id": OTHER_JOB})]
    for spec in specs:
        write_checkpoint(tmp_path, spec.job_id, "10")
    start = threading.Barrier(len(specs))
    outcomes: dict[str, str] = {}

    def race(spec: JobSpec) -> None:
        start.wait()
        try:
            publish(tmp_path, spec)
            outcomes[spec.job_id] = "published"
        except PublicationDestinationOwned as error:
            outcomes[spec.job_id] = str(error)

    threads = [threading.Thread(target=race, args=(spec,)) for spec in specs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    [winner] = [job for job, outcome in outcomes.items() if outcome == "published"]
    [loser] = [outcome for outcome in outcomes.values() if outcome != "published"]
    assert f"destination owned by {winner}" in loser
    published = parse_manifest((tmp_path / "gr00t" / "final" / ".labs-manifest.json").read_bytes())
    assert published.checkpoint.job_id == winner


def test_a_claim_left_by_an_abandoned_publication_is_resumed_by_the_same_job(tmp_path) -> None:
    spec = make_spec()

    with pytest.raises(AbandonPublication):
        publish(tmp_path, spec, RecordingProgress(abandon_after_objects=1))
    assert not (tmp_path / "gr00t" / "final").exists()

    publish(tmp_path, spec)

    assert (tmp_path / "gr00t" / "final" / ".publication_complete").is_file()


def test_a_claim_left_by_an_abandoned_publication_still_refuses_another_job(tmp_path) -> None:
    spec = make_spec()
    with pytest.raises(AbandonPublication):
        publish(tmp_path, spec, RecordingProgress(abandon_after_objects=1))
    other = spec.model_copy(update={"job_id": OTHER_JOB})
    write_checkpoint(tmp_path, other.job_id, "10")

    with pytest.raises(PublicationDestinationOwned, match=f"destination owned by {spec.job_id}"):
        publish(tmp_path, other)


def test_publish_refuses_an_unclaimed_destination_and_leaves_it_untouched(tmp_path) -> None:
    spec = make_spec()
    foreign = tmp_path / "gr00t" / "final"
    foreign.mkdir(parents=True)
    (foreign / ".stage_complete").write_text("")

    with pytest.raises(FileExistsError, match="not published by training"):
        publish(tmp_path, spec)

    assert (foreign / ".stage_complete").is_file()
    assert not (tmp_path / "gr00t" / ".final.claim.json").exists()


def test_a_retry_replaces_its_own_destination_left_without_a_marker(tmp_path) -> None:
    spec = make_spec()
    publish(tmp_path, spec)
    final = tmp_path / "gr00t" / "final"
    (final / ".publication_complete").unlink()
    (final / "partial").write_text("stale")

    publish(tmp_path, spec)

    assert not (final / "partial").exists()
    assert (final / ".publication_complete").is_file()


def test_a_completed_destination_without_a_claim_is_refused(tmp_path) -> None:
    spec = make_spec()
    final = tmp_path / "gr00t" / "final"
    final.mkdir(parents=True)
    (final / ".publication_complete").touch()

    with pytest.raises(FileExistsError, match="was not published by training"):
        publish(tmp_path, spec)


def test_progress_lines_come_from_the_run_directory_and_default_to_none(tmp_path) -> None:
    spec = make_spec()
    store = LocalArtifactStore(tmp_path)

    assert store.progress_lines(spec) == []
    run = tmp_path / ".training" / "runs" / spec.job_id
    run.mkdir(parents=True)
    (run / "progress.jsonl").write_text('{"event":"step","step":10}\n{"event":"eval","step":10,"loss":0.5}\n')

    assert store.progress_lines(spec) == ['{"event":"step","step":10}', '{"event":"eval","step":10,"loss":0.5}']


def test_failure_reason_comes_from_the_run_directory_and_defaults_to_none(tmp_path) -> None:
    spec = make_spec()
    store = LocalArtifactStore(tmp_path)

    assert store.failure_reason(spec) is None
    run = tmp_path / ".training" / "runs" / spec.job_id
    run.mkdir(parents=True)
    (run / "failure_reason.txt").write_text("dataset_integrity: meta/info.json")

    assert store.failure_reason(spec) == "dataset_integrity: meta/info.json"


def test_publish_reports_payload_bytes_and_each_copied_file(tmp_path) -> None:
    spec = make_spec()
    progress = RecordingProgress()

    publish(tmp_path, spec, progress)

    assert progress.total_bytes == 4
    assert progress.transferred_bytes == 4
    assert progress.events == ["started", "object", "object"]


def test_an_output_nothing_occupies_is_free(tmp_path) -> None:
    (tmp_path / "gr00t" / "final-2").mkdir(parents=True)

    assert LocalArtifactStore(tmp_path).output_taken(make_spec()) is False


def test_an_output_is_taken_once_published(tmp_path) -> None:
    publish(tmp_path, make_spec())

    assert LocalArtifactStore(tmp_path).output_taken(make_spec()) is True


def test_an_output_only_claimed_by_an_abandoned_publication_is_taken(tmp_path) -> None:
    with pytest.raises(AbandonPublication):
        publish(tmp_path, make_spec(), RecordingProgress(abandon_after_objects=1))
    assert not (tmp_path / "gr00t" / "final").exists()

    assert LocalArtifactStore(tmp_path).output_taken(make_spec()) is True


def test_an_output_holding_anything_else_is_taken(tmp_path) -> None:
    (tmp_path / "gr00t" / "final").mkdir(parents=True)

    assert LocalArtifactStore(tmp_path).output_taken(make_spec()) is True

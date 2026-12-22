from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pytest
from lerobot_fixture import HYPERPARAMS
from pipeline_artifacts.manifest import CheckpointManifest, ManifestFile, manifest_digest
from publication_fixture import payload_files

from training.adapters.json_repository import JsonJobRepository
from training.application.errors import PublicationDestinationOwned
from training.application.publication import PublicationLimits, Publisher
from training.domain.models import JobRecord, JobState, ProducedCheckpoint, Progress, PublishedCheckpointRef

MB = 1_000_000
JOB_ID = "job-00000000000000000000000000000001"
DATASET_DIGEST = "sha256:" + "d" * 64
TRAINER_VERSION = "lerobot==0.6.0"


class FakeClock:
    def __init__(self) -> None:
        self.seconds = 0.0

    def __call__(self) -> float:
        return self.seconds


@dataclass
class ObjectCopyingStore:
    """Copies `object_sizes` one by one, each taking `seconds_per_object` on `clock`"""

    clock: FakeClock
    object_sizes: list[int] = field(default_factory=lambda: [100 * MB])
    seconds_per_object: float = 1.0
    checkpoints: list[ProducedCheckpoint] = field(
        default_factory=lambda: [
            ProducedCheckpoint(step=10, path="/run/checkpoints/10"),
            ProducedCheckpoint(step=20, path="/run/checkpoints/20"),
        ]
    )
    copied: list[int] = field(default_factory=list)
    published_steps: list[int] = field(default_factory=list)
    after_each_object: list[object] = field(default_factory=list)
    repository: JsonJobRepository | None = None
    manifests: list[CheckpointManifest] = field(default_factory=list)
    owner: str | None = None
    trainer_progress: list[str] = field(default_factory=list)

    def committed_checkpoints(self, spec) -> list[ProducedCheckpoint]:
        return self.checkpoints

    def checkpoint_files(self, spec, produced) -> tuple[ManifestFile, ...]:
        return payload_files({f"object-{index}.bin": b"x" for index in range(len(self.object_sizes))})

    def run_complete(self, spec) -> bool:
        return True

    def progress_lines(self, spec) -> list[str]:
        return self.trainer_progress

    def publish_checkpoint(self, spec, produced, manifest, progress) -> PublishedCheckpointRef:
        if self.owner is not None:
            raise PublicationDestinationOwned(spec.output.uri, self.owner)
        self.manifests.append(manifest)
        self.published_steps.append(produced.step)
        progress.started(sum(self.object_sizes))
        for index, size in enumerate(self.object_sizes):
            self.clock.seconds += self.seconds_per_object
            progress.transferred(size)
            self.copied.append(index)
            if self.repository is not None:
                self.after_each_object.append(self.repository.get(spec.job_id))
            progress.object_copied()
        return PublishedCheckpointRef(uri=spec.output.uri, manifest_digest=manifest_digest(manifest))


def publishing_record(state: JobState = JobState.PUBLISHING, **spec_updates: object) -> JobRecord:
    created = datetime(2026, 9, 2, tzinfo=UTC)
    return JobRecord.model_validate(
        {
            "spec": {
                "job_id": JOB_ID,
                "recipe_id": "gr00t",
                "backend": "local",
                "dataset": {"type": "stored", "uri": "local:test-dataset", "manifest_digest": DATASET_DIGEST},
                "output": {"uri": "local:output"},
                "hyperparams": HYPERPARAMS,
                "contract": {"content": {}, "digest": "sha256:contract"},
                "policy_interface_digest": "sha256:" + "e" * 64,
                "image_digest": "sha256:" + "a" * 64,
                "trainer_version": TRAINER_VERSION,
            }
            | spec_updates,
            "state": state,
            "owner": "operator",
            "rendered_argv": ["lerobot-train"],
            "service_sha": "test-sha",
            "created_at": created,
            "updated_at": created,
            "handle": "handle-1",
        }
    )


def make_publisher(
    tmp_path,
    store: ObjectCopyingStore | None,
    clock: FakeClock,
    limits: PublicationLimits | None = None,
    now=None,
) -> tuple[Publisher, JsonJobRepository]:
    repository = JsonJobRepository(tmp_path)
    repository.create(publishing_record())
    publisher = Publisher(
        repository,
        {"local": store} if store is not None else {},
        now or (lambda: datetime(2026, 9, 2, 1, tzinfo=UTC)),
        clock,
        limits or PublicationLimits(min_bytes_per_second=100 * MB, slack_seconds=1, heartbeat_seconds=0),
    )
    return publisher, repository


def test_publishes_the_highest_committed_checkpoint(tmp_path) -> None:
    clock = FakeClock()
    store = ObjectCopyingStore(clock)
    publisher, repository = make_publisher(tmp_path, store, clock)

    publisher.publish(JOB_ID)

    published = repository.get(JOB_ID)
    assert published.state is JobState.SUCCEEDED
    assert store.published_steps == [20]


def test_a_succeeded_job_pins_its_output_by_the_manifest_the_store_published(tmp_path) -> None:
    clock = FakeClock()
    store = ObjectCopyingStore(clock)
    publisher, repository = make_publisher(tmp_path, store, clock)

    publisher.publish(JOB_ID)

    [manifest] = store.manifests
    assert repository.get(JOB_ID).output == PublishedCheckpointRef(
        uri="local:output", manifest_digest=manifest_digest(manifest)
    )


def test_the_published_manifest_links_the_checkpoint_to_its_job_dataset_and_trainer(tmp_path) -> None:
    clock = FakeClock()
    store = ObjectCopyingStore(clock)
    publisher, _ = make_publisher(tmp_path, store, clock)

    publisher.publish(JOB_ID)

    [manifest] = store.manifests
    assert manifest.files == store.checkpoint_files(None, None)
    details = manifest.checkpoint
    assert (details.job_id, details.step, details.dataset_manifest_digest) == (JOB_ID, 20, DATASET_DIGEST)
    assert (details.trainer_version, manifest.producer.version) == (TRAINER_VERSION, "test-sha")


def test_a_destination_owned_by_another_job_fails_publication_naming_the_owner(tmp_path) -> None:
    clock = FakeClock()
    store = ObjectCopyingStore(clock, owner="job-other")
    publisher, repository = make_publisher(tmp_path, store, clock)

    publisher.publish(JOB_ID)

    failed = repository.get(JOB_ID)
    assert failed.state is JobState.PUBLISH_FAILED
    assert failed.reason.startswith("destination owned by job-other")


TRAINED_LINES = ['{"event":"step","step":20,"total":20,"loss":0.1}']
TRAINED = Progress(current=20, total=20, message="loss=0.1", loss=0.1)


def test_a_finished_publication_keeps_the_training_progress_not_the_byte_counts(tmp_path) -> None:
    clock = FakeClock()
    store = ObjectCopyingStore(clock, object_sizes=[100 * MB, 300 * MB], trainer_progress=TRAINED_LINES)
    publisher, repository = make_publisher(tmp_path, store, clock)
    repository.save(publishing_record().model_copy(update={"progress": TRAINED}), expected=JobState.PUBLISHING)

    publisher.publish(JOB_ID)

    assert repository.get(JOB_ID).progress == TRAINED


@pytest.mark.parametrize("owner", [None, "job-other"], ids=["succeeded", "publish_failed"])
def test_a_re_entered_publication_drops_the_byte_counts_an_earlier_attempt_left(tmp_path, owner) -> None:
    clock = FakeClock()
    store = ObjectCopyingStore(clock, owner=owner, trainer_progress=TRAINED_LINES)
    publisher, repository = make_publisher(tmp_path, store, clock)
    interrupted = Progress(current=0, total=27 * 10**9, message="publishing checkpoint 20: 0.0/27.0 GB")
    repository.save(publishing_record().model_copy(update={"progress": interrupted}), expected=JobState.PUBLISHING)

    publisher.publish(JOB_ID)

    assert repository.get(JOB_ID).progress == TRAINED


@pytest.mark.parametrize("state", [JobState.SUCCEEDED, JobState.PUBLISH_FAILED])
def test_a_job_no_longer_publishing_is_left_alone(tmp_path, state) -> None:
    clock = FakeClock()
    store = ObjectCopyingStore(clock)
    publisher, repository = make_publisher(tmp_path, store, clock)
    repository.save(publishing_record(state), expected=JobState.PUBLISHING)

    publisher.publish(JOB_ID)

    assert repository.get(JOB_ID).state is state
    assert store.published_steps == []


def test_the_record_stays_publishing_with_bytes_copied_and_a_heartbeat(tmp_path) -> None:
    clock = FakeClock()
    store = ObjectCopyingStore(clock, object_sizes=[100 * MB, 300 * MB])
    ticks = iter(datetime(2026, 9, 2, 1, tzinfo=UTC) + timedelta(seconds=index) for index in range(100))
    publisher, repository = make_publisher(tmp_path, store, clock, now=lambda: next(ticks))
    store.repository = repository

    publisher.publish(JOB_ID)

    first, second = store.after_each_object
    assert (first.state, second.state) == (JobState.PUBLISHING, JobState.PUBLISHING)
    assert (first.progress.current, first.progress.total) == (100 * MB, 400 * MB)
    assert second.progress.current == 400 * MB
    assert "checkpoint 20" in second.progress.message
    assert first.updated_at < second.updated_at


def test_heartbeats_are_throttled_to_the_configured_interval(tmp_path) -> None:
    clock = FakeClock()
    store = ObjectCopyingStore(clock, object_sizes=[MB] * 4, seconds_per_object=1)
    limits = PublicationLimits(min_bytes_per_second=MB, slack_seconds=60, heartbeat_seconds=2)
    publisher, repository = make_publisher(tmp_path, store, clock, limits)
    store.repository = repository

    publisher.publish(JOB_ID)

    assert [record.progress.current for record in store.after_each_object] == [0, 2 * MB, 2 * MB, 4 * MB]


def test_exceeding_the_byte_scaled_deadline_fails_at_the_next_object_boundary(tmp_path) -> None:
    clock = FakeClock()
    # 300 MB at 100 MB/s plus 1 s slack is a 4 s deadline; the second object ends at 6 s
    store = ObjectCopyingStore(clock, object_sizes=[100 * MB] * 3, seconds_per_object=3)
    publisher, repository = make_publisher(tmp_path, store, clock)

    publisher.publish(JOB_ID)

    failed = repository.get(JOB_ID)
    assert failed.state is JobState.PUBLISH_FAILED
    assert "deadline" in failed.reason
    assert store.copied == [0, 1]


def test_a_slow_publication_within_its_deadline_succeeds(tmp_path) -> None:
    clock = FakeClock()
    store = ObjectCopyingStore(clock, object_sizes=[100 * MB] * 3, seconds_per_object=1.3)
    publisher, repository = make_publisher(tmp_path, store, clock)

    publisher.publish(JOB_ID)

    assert repository.get(JOB_ID).state is JobState.SUCCEEDED


def test_a_backend_without_an_artifact_store_fails_publication_with_the_reason(tmp_path) -> None:
    publisher, repository = make_publisher(tmp_path, None, FakeClock())

    publisher.publish(JOB_ID)

    failed = repository.get(JOB_ID)
    assert failed.state is JobState.PUBLISH_FAILED
    assert failed.reason == "no artifact store configured for backend 'local'"

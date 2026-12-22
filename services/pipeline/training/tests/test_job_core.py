from __future__ import annotations

from datetime import UTC, datetime

import pytest
from lerobot_fixture import HYPERPARAMS
from pydantic import TypeAdapter, ValidationError

from training.adapters.runtime import new_job_id
from training.domain.lifecycle import CANCELLABLE, IllegalJobTransition, transition
from training.domain.models import DatasetRef, JobRecord, JobSpec, JobState, StoredDatasetRef


def make_spec(**overrides: object) -> JobSpec:
    values: dict[str, object] = {
        "job_id": "job-01k4x4jj6f6n1w40e3y4gg7v9d",
        "recipe_id": "gr00t",
        "backend": "local",
        "dataset": {"type": "stored", "uri": "local:test-dataset", "manifest_digest": "sha256:" + "d" * 64},
        "output": {"uri": "local:output"},
        "hyperparams": HYPERPARAMS,
        "contract": {"content": {}, "digest": "sha256:contract"},
        "image_digest": "sha256:image",
        "trainer_version": "lerobot==0.7.0",
        "policy_interface_digest": "sha256:" + "e" * 64,
    }
    values.update(overrides)
    return JobSpec.model_validate(values)


def test_a_spec_refuses_an_unpinned_stored_dataset() -> None:
    with pytest.raises(ValidationError, match=r"needs dataset\.manifest_digest"):
        make_spec(dataset={"type": "stored", "uri": "local:data"})


def test_a_spec_refuses_a_stored_dataset_without_its_policy_interface_digest() -> None:
    with pytest.raises(ValidationError, match="needs policy_interface_digest"):
        make_spec(policy_interface_digest=None)


def test_a_spec_trains_only_on_a_stored_dataset() -> None:
    schema = TypeAdapter(DatasetRef).json_schema()

    assert set(schema["discriminator"]["mapping"]) == {"stored"}


def test_a_spec_refuses_an_unpinned_trainer_version() -> None:
    with pytest.raises(ValidationError, match="trainer_version"):
        make_spec(trainer_version=None)


@pytest.mark.parametrize("trainer_version", ["lerobot", "lerobot==", "==0.7.0", "lerobot>=0.7.0"])
def test_a_trainer_version_that_is_not_one_package_pinned_to_one_version_is_refused(trainer_version) -> None:
    with pytest.raises(ValidationError, match="trainer_version"):
        make_spec(trainer_version=trainer_version)


def test_a_spec_older_than_the_minimum_version_is_refused() -> None:
    with pytest.raises(ValidationError, match="spec_version"):
        make_spec(spec_version=3)


def test_job_spec_is_frozen_and_rejects_unknown_fields() -> None:
    spec = make_spec()

    assert spec.resources.gpu_count == 1
    with pytest.raises(ValidationError):
        spec.backend = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        make_spec(ignored_parameter=True)


@pytest.mark.parametrize("gpu_count", [0, 9])
def test_compute_resources_bound_gpu_count(gpu_count: int) -> None:
    with pytest.raises(ValidationError):
        make_spec(resources={"gpu_count": gpu_count})


def test_dataset_ref_is_discriminated_and_strict() -> None:
    spec = make_spec()

    assert isinstance(spec.dataset, StoredDatasetRef)
    with pytest.raises(ValidationError):
        make_spec(dataset={"type": "stored", "uri": "local:data", "query": "unused"})


def test_record_read_preserves_unknown_fields_recursively() -> None:
    persisted_spec = make_spec().model_dump(mode="json")
    persisted_spec.pop("resources")
    raw = {
        "spec": persisted_spec | {"future_spec_field": {"nested": True}},
        "state": "PENDING",
        "owner": "operator",
        "rendered_argv": ["lerobot-train"],
        "service_sha": "dev",
        "created_at": "2026-09-02T12:00:00Z",
        "future_record_field": "keep-me",
    }

    record = JobRecord.model_validate(raw)
    round_tripped = record.model_dump(mode="json")

    assert round_tripped["future_record_field"] == "keep-me"
    assert round_tripped["spec"]["future_spec_field"] == {"nested": True}
    assert record.spec.resources.gpu_count == 1


def test_job_ids_are_portable_and_unique() -> None:
    ids = {new_job_id() for _ in range(100)}

    assert len(ids) == 100
    assert all(job_id.startswith("job-") for job_id in ids)
    assert all(len(job_id) <= 63 for job_id in ids)
    assert all(job_id.replace("-", "").isalnum() and job_id == job_id.lower() for job_id in ids)


def make_record(state: JobState) -> JobRecord:
    return JobRecord(
        spec=make_spec(),
        state=state,
        owner="operator",
        rendered_argv=["lerobot-train"],
        service_sha="dev",
        created_at=datetime.now(UTC),
    )


@pytest.mark.parametrize(
    ("origin", "target"),
    [
        (JobState.PENDING, JobState.SUBMITTED),
        (JobState.SUBMITTED, JobState.RUNNING),
        (JobState.RUNNING, JobState.PUBLISHING),
        (JobState.PUBLISHING, JobState.SUCCEEDED),
        (JobState.PUBLISHING, JobState.PUBLISH_FAILED),
        (JobState.PUBLISH_FAILED, JobState.PUBLISHING),
        (JobState.RUNNING, JobState.CANCELLING),
        (JobState.CANCELLING, JobState.CANCELLED),
        (JobState.PENDING, JobState.UNKNOWN),
        (JobState.PENDING, JobState.FAILED),
        (JobState.PENDING, JobState.CANCELLING),
    ],
)
def test_legal_job_transitions(origin: JobState, target: JobState) -> None:
    record = make_record(origin)

    updated = transition(record, target)

    assert updated.state is target
    assert record.state is origin


@pytest.mark.parametrize(
    ("origin", "target"),
    [
        (JobState.PENDING, JobState.RUNNING),
        (JobState.RUNNING, JobState.SUBMITTED),
        (JobState.SUCCEEDED, JobState.RUNNING),
        (JobState.FAILED, JobState.PUBLISHING),
        (JobState.PENDING, JobState.CANCELLED),
    ],
)
def test_illegal_job_transitions_raise(origin: JobState, target: JobState) -> None:
    record = make_record(origin)

    with pytest.raises(IllegalJobTransition, match=f"{origin} -> {target}"):
        transition(record, target)


@pytest.mark.parametrize("state", sorted(JobState))
def test_exactly_the_cancellable_states_may_move_to_cancelling(state: JobState) -> None:
    record = make_record(state)

    try:
        transition(record, JobState.CANCELLING)
        reaches_cancelling = True
    except IllegalJobTransition:
        reaches_cancelling = False

    assert reaches_cancelling is (state in CANCELLABLE)

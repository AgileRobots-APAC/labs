from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from lerobot_fixture import HYPERPARAMS
from pydantic import ValidationError

from training.adapters.json_repository import DuplicateJob, JsonJobRepository, UnsupportedSpecVersion
from training.application.errors import StaleJobRecord, UnreadableJobRecord
from training.domain.models import JobRecord, JobSpec, JobState


def make_record(*, state: JobState = JobState.PENDING, reason: str | None = None) -> JobRecord:
    spec = JobSpec.model_validate(
        {
            "job_id": "job-01k4x4jj6f6n1w40e3y4gg7v9d",
            "recipe_id": "gr00t",
            "backend": "local",
            "dataset": {"type": "stored", "uri": "local:test-dataset", "manifest_digest": "sha256:" + "d" * 64},
            "policy_interface_digest": "sha256:" + "e" * 64,
            "output": {"uri": "local:output"},
            "hyperparams": HYPERPARAMS,
            "contract": {"content": {}, "digest": "sha256:contract"},
            "image_digest": "sha256:image",
            "trainer_version": "lerobot==0.7.0",
        }
    )
    return JobRecord(
        spec=spec,
        state=state,
        owner="operator",
        rendered_argv=("lerobot-train",),
        service_sha="dev",
        created_at=datetime.now(UTC),
        reason=reason,
    )


def test_create_get_and_list_records(tmp_path) -> None:
    store = JsonJobRepository(tmp_path)
    record = make_record()

    store.create(record)

    assert store.get(record.spec.job_id) == record
    assert store.list() == [record]
    with pytest.raises(DuplicateJob):
        store.create(record)


def test_list_skips_and_logs_a_record_this_version_cannot_read(tmp_path, caplog) -> None:
    store = JsonJobRepository(tmp_path)
    record = make_record()
    store.create(record)
    unreadable = tmp_path / "job-echo" / "record.json"
    unreadable.parent.mkdir()
    unreadable.write_text(json.dumps({"spec": {"job_id": "job-echo", "recipe_id": "echo"}}))

    assert store.list() == [record]
    assert "job-echo" in caplog.text


def test_get_reports_a_record_this_version_cannot_read_as_unreadable_not_as_a_validation_error(tmp_path) -> None:
    store = JsonJobRepository(tmp_path)
    unreadable = tmp_path / "job-echo" / "record.json"
    unreadable.parent.mkdir()
    unreadable.write_text(json.dumps({"spec": {"job_id": "job-echo", "recipe_id": "echo"}}))

    with pytest.raises(UnreadableJobRecord, match="job-echo"):
        store.get("job-echo")


def test_a_record_saved_before_a_hyperparameter_rule_existed_is_still_listed(tmp_path) -> None:
    store = JsonJobRepository(tmp_path)
    record = make_record()
    store.create(record)
    path = tmp_path / record.spec.job_id / "record.json"
    document = json.loads(path.read_text())
    # steps below save_freq: rejected for a new submission, but this job already ran with it
    document["spec"]["hyperparams"] |= {"steps": 1000, "save_freq": 5000, "log_freq": 1000}
    path.write_text(json.dumps(document))

    [listed] = store.list()

    assert listed.spec.hyperparams.save_freq == 5000


def test_a_stored_request_this_version_cannot_read_only_loses_the_copy(tmp_path) -> None:
    store = JsonJobRepository(tmp_path)
    record = make_record()
    store.create(record)
    path = tmp_path / record.spec.job_id / "record.json"
    document = json.loads(path.read_text())
    document["request"] = {"recipe_id": "gr00t", "dataset": "local:d", "output": "o", "owner": "a", "retired": 1}
    path.write_text(json.dumps(document))

    [listed] = store.list()

    assert listed.request is None
    with pytest.raises(ValidationError):
        JobRecord.model_validate(document)


def test_save_atomically_preserves_previous_record_when_replace_fails(tmp_path, monkeypatch) -> None:
    store = JsonJobRepository(tmp_path)
    original = make_record()
    store.create(original)
    updated = original.model_copy(update={"reason": "new reason"})

    def fail_replace(source, destination) -> None:
        raise OSError("injected replace failure")

    monkeypatch.setattr("training.adapters.atomic_file.os.replace", fail_replace)

    with pytest.raises(OSError, match="injected"):
        store.save(updated, expected=original.state)

    assert store.get(original.spec.job_id) == original
    assert list(tmp_path.rglob("*.tmp")) == []


def test_save_refuses_a_record_whose_stored_state_moved_on_and_keeps_the_stored_one(tmp_path) -> None:
    store = JsonJobRepository(tmp_path)
    original = make_record()
    store.create(original)
    moved_on = original.model_copy(update={"state": JobState.CANCELLED})
    store.save(moved_on, expected=original.state)

    with pytest.raises(StaleJobRecord, match=f"is CANCELLED, not {original.state}"):
        store.save(original.model_copy(update={"reason": "stale"}), expected=original.state)

    assert store.get(original.spec.job_id) == moved_on


@pytest.mark.parametrize("stored", ["{not json", "[]", '{"spec": {}}', '{"state": "MELTED"}'])
def test_save_over_a_garbled_record_reports_it_unreadable_and_leaves_it(tmp_path, stored: str) -> None:
    store = JsonJobRepository(tmp_path)
    original = make_record()
    store.create(original)
    path = tmp_path / original.spec.job_id / "record.json"
    path.write_text(stored)

    with pytest.raises(UnreadableJobRecord, match=original.spec.job_id):
        store.save(original, expected=original.state)

    assert path.read_text() == stored


def test_unknown_fields_survive_store_update(tmp_path) -> None:
    store = JsonJobRepository(tmp_path)
    raw = make_record().model_dump(mode="json") | {"future_record_field": "keep"}
    raw["spec"] |= {"future_spec_field": [1, 2, 3]}
    job_dir = tmp_path / raw["spec"]["job_id"]
    job_dir.mkdir(parents=True)
    (job_dir / "record.json").write_text(json.dumps(raw))

    record = store.get(raw["spec"]["job_id"])
    store.save(record.model_copy(update={"reason": "updated"}), expected=record.state)
    persisted = json.loads((job_dir / "record.json").read_text())

    assert persisted["future_record_field"] == "keep"
    assert persisted["spec"]["future_spec_field"] == [1, 2, 3]


def test_newer_spec_is_readable_but_not_rewritten(tmp_path) -> None:
    store = JsonJobRepository(tmp_path, supported_spec_version=3)
    raw = make_record().model_dump(mode="json")
    raw["spec"]["spec_version"] = 4
    job_dir = tmp_path / raw["spec"]["job_id"]
    job_dir.mkdir(parents=True)
    record_path = job_dir / "record.json"
    record_path.write_text(json.dumps(raw))

    record = store.get(raw["spec"]["job_id"])

    assert record.spec.spec_version == 4
    with pytest.raises(UnsupportedSpecVersion, match="4"):
        store.save(record, expected=record.state)


def test_a_record_older_than_the_minimum_spec_version_is_unreadable_and_skipped(tmp_path) -> None:
    store = JsonJobRepository(tmp_path)
    raw = make_record().model_dump(mode="json")
    raw["spec"]["spec_version"] = 3
    (tmp_path / raw["spec"]["job_id"]).mkdir()
    (tmp_path / raw["spec"]["job_id"] / "record.json").write_text(json.dumps(raw))

    with pytest.raises(UnreadableJobRecord, match="spec_version"):
        store.get(raw["spec"]["job_id"])
    assert store.list() == []


def test_a_spec_refuses_a_caller_dataset_digest() -> None:
    with pytest.raises(ValueError, match="dataset_digest"):
        JobSpec.model_validate(make_record().spec.model_dump() | {"dataset_digest": "sha256:dataset"})

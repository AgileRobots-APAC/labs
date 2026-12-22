from __future__ import annotations

from dataclasses import dataclass

from publication_fixture import PUBLISHED_DATASET as DATASET
from publication_fixture import published_record as record

from training.adapters.json_repository import JsonJobRepository
from training.application.artifact_report import (
    ArtifactReporter,
    InferenceHoldings,
    InferenceUnavailable,
    InferenceUse,
)
from training.domain.models import JobRecord, JobState, PublishedCheckpointRef

FIRST = "sha256:" + "1" * 64
SECOND = "sha256:" + "2" * 64


@dataclass
class FakeInference:
    holdings_value: InferenceHoldings | None = None
    error: str | None = None

    def holdings(self) -> InferenceHoldings:
        if self.error is not None:
            raise InferenceUnavailable(self.error)
        return self.holdings_value or InferenceHoldings(staged=frozenset(), loaded=None)


def reporter(tmp_path, records: list[JobRecord], inference: FakeInference | None) -> ArtifactReporter:
    repository = JsonJobRepository(tmp_path)
    for item in records:
        repository.create(item)
    return ArtifactReporter(repository, inference)


def test_lists_only_published_outputs_with_their_job_and_dataset_newest_first(tmp_path) -> None:
    records = [record(1, output_digest=FIRST), record(2, state=JobState.FAILED), record(3, output_digest=SECOND)]

    report = reporter(tmp_path, records, FakeInference()).report()

    assert [(item.output, item.job_id, item.dataset) for item in report.outputs] == [
        (PublishedCheckpointRef(uri="local:output-3", manifest_digest=SECOND), records[2].spec.job_id, DATASET),
        (PublishedCheckpointRef(uri="local:output-1", manifest_digest=FIRST), records[0].spec.job_id, DATASET),
    ]
    assert report.outputs[0].published_at == records[2].updated_at


def test_names_the_jobs_that_train_from_an_output(tmp_path) -> None:
    records = [
        record(1, output_digest=FIRST),
        record(2, state=JobState.RUNNING, base_checkpoint="local:output-1"),
        record(3, state=JobState.FAILED, base_checkpoint="local:output-1"),
    ]

    [output] = reporter(tmp_path, records, FakeInference()).report().outputs

    assert output.base_of == (records[1].spec.job_id, records[2].spec.job_id)


def test_inference_use_is_matched_by_manifest_digest(tmp_path) -> None:
    holdings = InferenceHoldings(staged=frozenset({FIRST, SECOND}), loaded=SECOND)
    unstaged = "sha256:" + "3" * 64
    records = [record(1, output_digest=FIRST), record(2, output_digest=SECOND), record(3, output_digest=unstaged)]

    report = reporter(tmp_path, records, FakeInference(holdings)).report()

    assert {item.output.uri: item.inference for item in report.outputs} == {
        "local:output-1": InferenceUse(staged=True, loaded=False),
        "local:output-2": InferenceUse(staged=True, loaded=True),
        "local:output-3": InferenceUse(staged=False, loaded=False),
    }
    assert report.inference_unavailable is None


def test_inference_use_is_unknown_rather_than_unused_when_inference_cannot_answer(tmp_path) -> None:
    report = reporter(tmp_path, [record(1, output_digest=FIRST)], FakeInference(error="connection refused")).report()

    assert [item.inference for item in report.outputs] == [None]
    assert report.inference_unavailable == "connection refused"


def test_inference_use_is_unknown_without_a_configured_inference_service(tmp_path) -> None:
    report = reporter(tmp_path, [record(1, output_digest=FIRST)], None).report()

    assert [item.inference for item in report.outputs] == [None]
    assert report.inference_unavailable == "no inference service configured (training.inference_url)"

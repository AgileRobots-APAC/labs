"""Published outputs and who consumes them, so retention can trace every reference before deleting."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from training.application.ports import JobRepository
from training.domain.models import JobRecord, JobState, PublishedCheckpointRef, StoredDatasetRef

_NOT_CONFIGURED = "no inference service configured (training.inference_url)"


class InferenceUnavailable(Exception):
    pass


@dataclass(frozen=True)
class InferenceHoldings:
    staged: frozenset[str]  # manifest digests of the published outputs staged on the station
    loaded: str | None  # manifest digest of the loaded one


class InferenceCheckpoints(Protocol):
    # Raises InferenceUnavailable when inference cannot answer
    def holdings(self) -> InferenceHoldings: ...


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class InferenceUse(_Frozen):
    staged: bool
    loaded: bool


class PublishedOutput(_Frozen):
    output: PublishedCheckpointRef
    job_id: str
    recipe_id: str
    backend: str
    published_at: datetime | None
    dataset: StoredDatasetRef | None
    base_of: tuple[str, ...]  # jobs that train from this output
    inference: InferenceUse | None  # None is unknown, never unused: inference unreachable


class ArtifactReport(_Frozen):
    outputs: tuple[PublishedOutput, ...]
    inference_unavailable: str | None = None


class ArtifactReporter:
    """Lists the outputs this service published, from its job records"""

    def __init__(self, repository: JobRepository, inference: InferenceCheckpoints | None) -> None:
        self._repository = repository
        self._inference = inference

    def report(self) -> ArtifactReport:
        records = sorted(self._repository.list(), key=lambda record: record.created_at, reverse=True)
        holdings, unavailable = self._holdings()
        trained_from: dict[str, list[str]] = {}
        for record in records:
            if record.spec.base_checkpoint is not None:
                trained_from.setdefault(record.spec.base_checkpoint.uri, []).append(record.spec.job_id)
        outputs = tuple(
            self._published(record, record.output, tuple(sorted(trained_from.get(record.output.uri, ()))), holdings)
            for record in records
            if record.state is JobState.SUCCEEDED and record.output is not None
        )
        return ArtifactReport(outputs=outputs, inference_unavailable=unavailable)

    def _holdings(self) -> tuple[InferenceHoldings | None, str | None]:
        if self._inference is None:
            return None, _NOT_CONFIGURED
        try:
            return self._inference.holdings(), None
        except InferenceUnavailable as error:
            return None, str(error)

    @staticmethod
    def _published(
        record: JobRecord,
        output: PublishedCheckpointRef,
        base_of: tuple[str, ...],
        holdings: InferenceHoldings | None,
    ) -> PublishedOutput:
        digest = output.manifest_digest
        spec = record.spec
        return PublishedOutput(
            output=output,
            job_id=spec.job_id,
            recipe_id=spec.recipe_id,
            backend=spec.backend,
            published_at=record.updated_at,
            dataset=spec.dataset,
            base_of=base_of,
            inference=(
                InferenceUse(staged=digest in holdings.staged, loaded=digest == holdings.loaded)
                if holdings is not None
                else None
            ),
        )

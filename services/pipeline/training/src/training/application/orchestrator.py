from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext, suppress
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from training.application.compact_submission import CompactSubmissionResolver
from training.application.errors import (
    InvalidPublicationState,
    NotSubmitted,
    OutputTaken,
    PreflightError,
    StaleJobRecord,
    SubmissionRefused,
    UnknownBackend,
    UnknownRecipe,
)
from training.application.ports import ArtifactStore, JobRepository, PreflightChecks, Recipe, TrainingBackend
from training.application.progress import progress_events
from training.application.resources import MemoryHold
from training.application.submission import SubmissionPlanner, SubmitJob
from training.domain.lifecycle import CANCELLABLE, HOLDS_RESOURCES, MAY_PUBLISH, transition
from training.domain.models import (
    CompactSubmitJob,
    CompatibleJobSpec,
    JobRecord,
    JobSpec,
    JobState,
    LogPage,
    ProgressEvent,
)

_OPERATOR_CANCEL = "cancelled: requested by an operator"


class DryRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    spec: JobSpec
    rendered_argv: tuple[str, ...]


class JobFilter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    state: JobState | None = None
    recipe: str | None = None
    backend: str | None = None


class Orchestrator:
    def __init__(
        self,
        repository: JobRepository,
        recipes: Mapping[str, Recipe],
        backends: Mapping[str, TrainingBackend],
        preflight: PreflightChecks,
        service_sha: str,
        new_job_id: Callable[[], str],
        now: Callable[[], datetime],
        planner: SubmissionPlanner | None = None,
        artifacts: Mapping[str, ArtifactStore] | None = None,
        submission_refusals: Mapping[str, str] | None = None,
        admission: AbstractContextManager[object] | None = None,
    ) -> None:
        self._repository = repository
        self._recipes = recipes
        self._backends = backends
        self._preflight = preflight
        self._service_sha = service_sha
        self._new_job_id = new_job_id
        self._now = now
        self._planner = planner or SubmissionPlanner()
        self._artifacts = artifacts or {}
        # Backend -> why it takes no new jobs; it still serves dry runs and the jobs it already holds
        self._submission_refusals = submission_refusals or {}
        # Serializes sizing a job against held memory with recording it, so concurrent submits can't both fit
        self._admission = admission or nullcontext()

    def dry_run(self, command: SubmitJob) -> DryRunResult:
        recipe = self._recipe(command.recipe_id)
        self._backend(command.backend)
        spec = self._planner.plan(command, recipe, self._new_job_id(), held=self._memory_holds(command.backend))
        self._preflight.run_deterministic(spec, recipe)
        self._require_free_output(spec)
        self._preflight.run_environmental(spec, recipe)
        argv = recipe.render(spec)
        self._backend(spec.backend).check_submittable(spec)
        return DryRunResult(spec=spec, rendered_argv=tuple(argv))

    def _memory_holds(self, backend: str) -> list[MemoryHold]:
        return [
            MemoryHold(record.spec.job_id, record.state, record.spec.resources.memory_mib)
            for record in self._repository.list()
            if record.spec.backend == backend and record.state in HOLDS_RESOURCES
        ]

    def _require_free_output(self, spec: JobSpec) -> None:
        """Refuses up front an output publication would refuse; the publish-time claim stays authoritative."""
        for record in self._repository.list():
            if record.state in MAY_PUBLISH and record.spec.output.uri == spec.output.uri:
                raise OutputTaken(spec.output.uri, f"job {record.spec.job_id} ({record.state})")
        store = self._artifacts.get(spec.backend)
        if store is None:
            return
        try:
            taken = store.output_taken(spec)
        except ValueError as error:
            raise PreflightError(str(error)) from error
        if taken:
            raise OutputTaken(spec.output.uri, "an existing artifact")

    def submit_compact(self, resolver: CompactSubmissionResolver, command: CompactSubmitJob) -> JobRecord:
        # Refuse before resolving, which already reads the dataset
        self._require_submittable(resolver.backend)
        return self.submit(resolver.resolve(command), command)

    def submit(self, command: SubmitJob, request: CompactSubmitJob | None = None) -> JobRecord:
        self._require_submittable(command.backend)
        with self._admission:
            prepared = self.dry_run(command)
            spec = prepared.spec
            argv = list(prepared.rendered_argv)
            backend = self._backend(spec.backend)
            now = self._now()
            record = JobRecord(
                spec=CompatibleJobSpec.model_validate(spec.model_dump(mode="python")),
                state=JobState.PENDING,
                owner=command.owner,
                rendered_argv=tuple(argv),
                service_sha=self._service_sha,
                created_at=now,
                updated_at=now,
                request=request,
            )
            self._repository.create(record)
        try:
            handle = backend.submit(spec, argv)
        except NotSubmitted as error:
            failed = transition(record, JobState.FAILED, reason=str(error), updated_at=self._now())
            # Cancelled meanwhile: the reconciler finds no backend job and closes it
            with suppress(StaleJobRecord):
                self._repository.save(failed, expected=JobState.PENDING)
            raise
        submitted = transition(record, JobState.SUBMITTED, handle=handle, updated_at=self._now())
        try:
            self._repository.save(submitted, expected=JobState.PENDING)
        except StaleJobRecord:
            return self._settle_raced_submission(backend, spec.job_id, handle)
        return submitted

    def _settle_raced_submission(self, backend: TrainingBackend, job_id: str, handle: str) -> JobRecord:
        current = self._repository.get(job_id)
        # Otherwise the reconciler adopted this same job while submit ran, which is already tracked
        if current.state not in (JobState.CANCELLING, JobState.CANCELLED):
            return current
        backend.cancel(handle, current.reason or _OPERATOR_CANCEL)
        if current.handle is not None:
            return current
        attached = current.model_copy(update={"handle": handle})
        try:
            self._repository.save(attached, expected=current.state)
        except StaleJobRecord:
            # The reconciler settled it meanwhile and stops the job too if it finds it by id
            return self._repository.get(job_id)
        return attached

    def get(self, job_id: str) -> JobRecord:
        return self._repository.get(job_id)

    def list_jobs(self, filters: JobFilter | None = None) -> list[JobRecord]:
        filters = filters or JobFilter()
        return [record for record in self._repository.list() if self._matches(record, filters)]

    def cancel(self, job_id: str) -> JobRecord:
        record = self._repository.get(job_id)
        if record.state not in CANCELLABLE:
            return record
        # PENDING has no handle yet: submit or the reconciler stops the backend job once it exists
        if record.state is not JobState.PENDING:
            if record.handle is None:
                raise RuntimeError(f"job {job_id} has state {record.state} without a backend handle")
            self._backend(record.spec.backend).cancel(record.handle, _OPERATOR_CANCEL)
        cancelling = transition(record, JobState.CANCELLING, reason=_OPERATOR_CANCEL, updated_at=self._now())
        try:
            self._repository.save(cancelling, expected=record.state)
        except StaleJobRecord:
            # The job only moves forward, so this ends once it settles or leaves the cancellable states
            return self.cancel(job_id)
        return cancelling

    def retry_publication(self, job_id: str) -> JobRecord:
        record = self._repository.get(job_id)
        if record.state is not JobState.PUBLISH_FAILED:
            raise InvalidPublicationState(f"job {job_id} is {record.state}, expected PUBLISH_FAILED")
        publishing = transition(record, JobState.PUBLISHING, reason=None, updated_at=self._now())
        self._repository.save(publishing, expected=JobState.PUBLISH_FAILED)
        return publishing

    def logs(self, job_id: str, cursor: str | None = None) -> LogPage:
        record = self._repository.get(job_id)
        if record.handle is None:
            return LogPage(lines=())
        return self._backend(record.spec.backend).logs(record.handle, cursor)

    def progress(self, job_id: str) -> list[ProgressEvent]:
        record = self._repository.get(job_id)
        store = self._artifacts.get(record.spec.backend)
        return progress_events(store.progress_lines(record.spec)) if store is not None else []

    def _require_submittable(self, backend: str) -> None:
        if backend in self._submission_refusals:
            raise SubmissionRefused(backend, self._submission_refusals[backend])

    def _recipe(self, recipe_id: str) -> Recipe:
        try:
            return self._recipes[recipe_id]
        except KeyError:
            raise UnknownRecipe(recipe_id) from None

    def _backend(self, backend_name: str) -> TrainingBackend:
        try:
            return self._backends[backend_name]
        except KeyError:
            raise UnknownBackend(backend_name) from None

    @staticmethod
    def _matches(record: JobRecord, filters: JobFilter) -> bool:
        return (
            (filters.state is None or record.state is filters.state)
            and (filters.recipe is None or record.spec.recipe_id == filters.recipe)
            and (filters.backend is None or record.spec.backend == filters.backend)
        )

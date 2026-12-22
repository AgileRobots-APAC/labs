from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import ClassVar, TypeVar

import pytest
from lerobot_fixture import HYPERPARAMS
from pipeline_artifacts.manifest import ManifestFile, manifest_digest

from training.adapters.json_repository import JsonJobRepository
from training.application.compact_submission import BackendDefaults, CompactSubmissionResolver
from training.application.errors import NotSubmitted, OutputTaken, PreflightError, SubmissionRefused
from training.application.orchestrator import Orchestrator
from training.application.ports import ManifestedDataset
from training.application.publication import PublicationLimits, Publisher
from training.application.reconciler import Reconciler
from training.application.resources import ResourceLimits, Shape
from training.application.submission import SubmissionPlanner, SubmitJob
from training.domain.models import (
    BackendJobState,
    CompactSubmitJob,
    Gr00tHyperParams,
    JobState,
    LogPage,
    PolicyContractSnapshot,
    ProducedCheckpoint,
    PublishedCheckpointRef,
)

Result = TypeVar("Result")


@dataclass
class FakePreflight:
    calls: list[str] = field(default_factory=list)
    specs: list = field(default_factory=list)

    def run_deterministic(self, spec, recipe) -> None:
        self.calls.append("deterministic")
        self.specs.append(spec)

    def run_environmental(self, spec, recipe) -> None:
        self.calls.append("environmental")
        self.specs.append(spec)


class FakeRecipe:
    recipe_id = "fake"
    supported_backends = frozenset({"fake"})
    expected_contract_digest = None
    stock_base_checkpoint = None
    smoke_hyperparams: ClassVar[dict[str, object]] = {}
    hyperparameter_model = Gr00tHyperParams
    smoke_episodes_per_task = 2
    required_codebase_version = "v3.0"
    trainer_version = "fake==1"

    def render(self, spec) -> list[str]:
        return ["train", f"--steps={spec.hyperparams.steps}"]


class FixedManifests:
    def read(self, dataset_uri: str) -> ManifestedDataset:
        contract = PolicyContractSnapshot(content={}, digest="sha256:contract")
        return ManifestedDataset("sha256:" + "d" * 64, contract, "sha256:" + "e" * 64, "fake")


class FakeBackend:
    name = "fake"
    enforces_runtime_timeout = True

    def __init__(self, store: JsonJobRepository) -> None:
        self.store = store
        self.submit_calls: list[tuple[str, tuple[str, ...]]] = []
        self.cancel_calls: list[str] = []
        self.cancel_reasons: list[str] = []
        self.found_handle: str | None = None
        self.poll_result = BackendJobState(state="RUNNING")
        self.fail_submit = False
        self.refusal: str | None = None
        self.not_submitted: str | None = None

    def check_submittable(self, spec) -> None:
        if self.refusal is not None:
            raise PreflightError(self.refusal)

    def submit(self, spec, argv) -> str:
        assert self.store.get(spec.job_id).state is JobState.PENDING
        self.submit_calls.append((spec.job_id, tuple(argv)))
        if self.fail_submit:
            raise RuntimeError("submit failed")
        if self.not_submitted is not None:
            raise NotSubmitted(self.not_submitted)
        return f"handle-{spec.job_id}"

    def poll(self, handle: str) -> BackendJobState:
        return self.poll_result

    def cancel(self, handle: str, reason: str) -> None:
        self.cancel_calls.append(handle)
        self.cancel_reasons.append(reason)

    def logs(self, handle: str, cursor: str | None) -> LogPage:
        return LogPage(lines=("hello",), next_cursor=None)

    def find_by_job_id(self, job_id: str) -> str | None:
        return self.found_handle


class ImmediateCallRunner:
    def call(self, function: Callable[..., Result], *args: object) -> Result:
        return function(*args)


@dataclass
class FakeArtifactStore:
    complete: bool = True
    checkpoints: list[ProducedCheckpoint] = field(
        default_factory=lambda: [ProducedCheckpoint(step=10, path="/run/checkpoints/10")]
    )
    fail_publish: bool = False
    published_output: PublishedCheckpointRef | None = None
    publish_error: Exception | None = None
    lines: list[str] = field(default_factory=list)
    launch_failure: str | None = None
    taken_outputs: set[str] = field(default_factory=set)
    unpublishable_outputs: set[str] = field(default_factory=set)
    checked_outputs: list[str] = field(default_factory=list)

    def output_taken(self, spec) -> bool:
        self.checked_outputs.append(spec.output.uri)
        if spec.output.uri in self.unpublishable_outputs:
            raise ValueError(f"store cannot publish {spec.output.uri!r}")
        return spec.output.uri in self.taken_outputs

    def committed_checkpoints(self, spec) -> list[ProducedCheckpoint]:
        return self.checkpoints

    def checkpoint_files(self, spec, produced) -> tuple[ManifestFile, ...]:
        return (ManifestFile(path="weights.bin", size=1, sha256="b" * 64),)

    def failure_reason(self, spec) -> str | None:
        return self.launch_failure

    def run_complete(self, spec) -> bool:
        return self.complete

    def progress_lines(self, spec) -> list[str]:
        return self.lines

    def publish_checkpoint(self, spec, produced, manifest, progress) -> PublishedCheckpointRef:
        if self.publish_error is not None:
            raise self.publish_error
        if self.fail_publish:
            raise OSError("publication unavailable")
        return self.published_output or PublishedCheckpointRef(
            uri=spec.output.uri, manifest_digest=manifest_digest(manifest)
        )


@dataclass
class RecordingObserver:
    timeouts: list[tuple[str, str, str]] = field(default_factory=list)
    runnable_timeouts: list[tuple[str, str, int]] = field(default_factory=list)
    reconcile_failures: list[tuple[str, str, str]] = field(default_factory=list)
    unplaceable: list[tuple[str, str, str]] = field(default_factory=list)
    runtime_timeouts: list[tuple[str, str, int]] = field(default_factory=list)

    def timed_out(self, job_id: str, backend: str, operation: str) -> None:
        self.timeouts.append((job_id, backend, operation))

    def runnable_timeout_exceeded(self, job_id: str, backend: str, timeout_seconds: int) -> None:
        self.runnable_timeouts.append((job_id, backend, timeout_seconds))

    def runtime_timeout_exceeded(self, job_id: str, backend: str, timeout_seconds: int) -> None:
        self.runtime_timeouts.append((job_id, backend, timeout_seconds))

    def reconcile_failed(self, job_id: str, backend: str, error: str) -> None:
        self.reconcile_failures.append((job_id, backend, error))

    def unplaceable_cancelled(self, job_id: str, backend: str, reason: str) -> None:
        self.unplaceable.append((job_id, backend, reason))


def request(output: str = "local:output") -> SubmitJob:
    return SubmitJob.model_validate(
        {
            "recipe_id": "fake",
            "backend": "fake",
            "dataset": {"type": "stored", "uri": "local:test-dataset"},
            "output": {"uri": output},
            "hyperparams": HYPERPARAMS,
            "image_digest": "sha256:" + "a" * 64,
            "owner": "operator",
        }
    )


def make_orchestrator(tmp_path, artifacts=None, planner=None, submission_refusals=None, admission=None):
    store = JsonJobRepository(tmp_path)
    backend = FakeBackend(store)
    preflight = FakePreflight()
    job_ids = iter(f"job-{index:032x}" for index in range(1, 100))
    orchestrator = Orchestrator(
        repository=store,
        recipes={"fake": FakeRecipe()},
        backends={"fake": backend},
        preflight=preflight,
        service_sha="test-sha",
        new_job_id=lambda: next(job_ids),
        now=lambda: datetime(2026, 9, 2, tzinfo=UTC),
        planner=planner or SubmissionPlanner(manifests=FixedManifests()),
        artifacts={"fake": artifacts} if artifacts is not None else None,
        submission_refusals=submission_refusals,
        admission=admission,
    )
    return orchestrator, store, backend, preflight


class InlinePublications:
    def __init__(self, publish: Callable[[str], None]) -> None:
        self._publish = publish

    def schedule(self, job_id: str) -> None:
        self._publish(job_id)


@dataclass
class RecordingPublications:
    store: JsonJobRepository
    scheduled: list[tuple[str, JobState]] = field(default_factory=list)

    def schedule(self, job_id: str) -> None:
        self.scheduled.append((job_id, self.store.get(job_id).state))


def make_reconciler(
    store,
    backend,
    calls=None,
    observer=None,
    artifacts=None,
    now=None,
    runnable_timeout_seconds=None,
    publications=None,
) -> Reconciler:
    now = now or (lambda: datetime(2026, 9, 2, tzinfo=UTC))
    stores = {"fake": artifacts} if artifacts is not None else None
    publisher = Publisher(
        store,
        stores or {},
        now,
        lambda: 0.0,
        PublicationLimits(min_bytes_per_second=1, slack_seconds=60),
    )
    return Reconciler(
        store,
        {"fake": backend},
        calls or ImmediateCallRunner(),
        observer or RecordingObserver(),
        now,
        publications or InlinePublications(publisher.publish),
        artifacts=stores,
        runnable_timeout_seconds=runnable_timeout_seconds,
    )


def test_submit_preflights_persists_before_dispatch_and_records_exact_argv(tmp_path) -> None:
    orchestrator, store, backend, preflight = make_orchestrator(tmp_path)

    record = orchestrator.submit(request())

    assert preflight.calls == ["deterministic", "environmental"]
    assert backend.submit_calls == [(record.spec.job_id, ("train", "--steps=20"))]
    assert record.state is JobState.SUBMITTED
    assert record.rendered_argv == ("train", "--steps=20")
    assert record.handle == f"handle-{record.spec.job_id}"
    assert store.get(record.spec.job_id) == record


def test_submit_to_a_refused_backend_is_rejected_before_any_planning_or_dispatch(tmp_path) -> None:
    orchestrator, store, backend, preflight = make_orchestrator(tmp_path, submission_refusals={"fake": "turned off"})

    with pytest.raises(SubmissionRefused, match=r"'fake'.*turned off"):
        orchestrator.submit(request())

    assert preflight.calls == []
    assert store.list() == []
    assert backend.submit_calls == []


class UnreachableDatasetStats:
    def has_quantile_stats(self, _dataset_uri: str) -> bool:
        raise AssertionError("a refused submission must not read the dataset")


def test_compact_submit_to_a_refused_backend_is_rejected_before_resolving(tmp_path) -> None:
    orchestrator, store, _, _ = make_orchestrator(tmp_path, submission_refusals={"fake": "turned off"})
    resolver = CompactSubmissionResolver("fake", {}, UnreachableDatasetStats(), BackendDefaults(output_root="local:"))
    command = CompactSubmitJob(recipe_id="fake", dataset="local:test-dataset", output="run-1", owner="operator")

    with pytest.raises(SubmissionRefused, match="turned off"):
        orchestrator.submit_compact(resolver, command)

    assert store.list() == []


def test_a_refused_backend_still_answers_dry_runs(tmp_path) -> None:
    orchestrator, _, _, _ = make_orchestrator(tmp_path, submission_refusals={"fake": "turned off"})

    assert orchestrator.dry_run(request()).rendered_argv == ("train", "--steps=20")


def test_dry_run_preflights_and_renders_without_side_effects(tmp_path) -> None:
    orchestrator, store, backend, preflight = make_orchestrator(tmp_path)

    result = orchestrator.dry_run(request())

    assert result.spec.job_id == "job-00000000000000000000000000000001"
    assert result.rendered_argv == ("train", "--steps=20")
    assert preflight.calls == ["deterministic", "environmental"]
    assert store.list() == []
    assert backend.submit_calls == []


def test_a_job_the_backend_would_refuse_fails_preflight_without_a_record(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    backend.refusal = "overrides too long"

    with pytest.raises(PreflightError, match="overrides too long"):
        orchestrator.dry_run(request())
    with pytest.raises(PreflightError, match="overrides too long"):
        orchestrator.submit(request())

    assert store.list() == []
    assert backend.submit_calls == []


def test_submit_preserves_backend_neutral_compute_request(tmp_path) -> None:
    orchestrator, _, _, _ = make_orchestrator(tmp_path)
    command = request().model_dump(mode="python") | {"resources": {"gpu_count": 4}}

    record = orchestrator.submit(SubmitJob.model_validate(command))

    assert record.spec.resources.gpu_count == 4


HOST_SHAPE = Shape(vcpu=32, memory_mib=100000)


def memory_capped_orchestrator(tmp_path):
    limits = {"fake": ResourceLimits(defaults={1: HOST_SHAPE}, maximum=HOST_SHAPE)}
    return make_orchestrator(tmp_path, planner=SubmissionPlanner(manifests=FixedManifests(), resource_limits=limits))


def sized(memory_mib: int, output: str) -> SubmitJob:
    return SubmitJob.model_validate(
        request(output).model_dump(mode="python") | {"resources": {"memory_mib": memory_mib}}
    )


@pytest.mark.parametrize("state", [JobState.SUBMITTED, JobState.RUNNING, JobState.CANCELLING])
def test_submit_refuses_memory_a_live_job_on_the_backend_already_holds(tmp_path, state: JobState) -> None:
    orchestrator, store, backend, _ = memory_capped_orchestrator(tmp_path)
    first = orchestrator.submit(request())
    if state is not JobState.SUBMITTED:
        store.save(first.model_copy(update={"state": state}), expected=first.state)

    with pytest.raises(PreflightError, match=f"active jobs hold 100000 .*: {first.spec.job_id} {state} 100000$"):
        orchestrator.submit(request())
    assert len(backend.submit_calls) == 1


def test_two_jobs_sized_to_share_the_backend_both_run(tmp_path) -> None:
    orchestrator, _, backend, _ = memory_capped_orchestrator(tmp_path)

    orchestrator.submit(sized(50000, "local:first"))
    orchestrator.submit(sized(50000, "local:second"))

    assert len(backend.submit_calls) == 2


@pytest.mark.parametrize("state", [JobState.PUBLISHING, JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED])
def test_a_job_whose_trainer_has_exited_frees_its_memory(tmp_path, state: JobState) -> None:
    orchestrator, store, backend, _ = memory_capped_orchestrator(tmp_path)
    first = orchestrator.submit(request())
    store.save(first.model_copy(update={"state": state}), expected=first.state)

    orchestrator.submit(request("local:second"))

    assert len(backend.submit_calls) == 2


def test_jobs_on_another_backend_hold_no_memory_here(tmp_path) -> None:
    orchestrator, store, backend, _ = memory_capped_orchestrator(tmp_path)
    first = orchestrator.submit(request())
    elsewhere = first.spec.model_copy(update={"backend": "other"})
    store.save(first.model_copy(update={"spec": elsewhere}), expected=first.state)

    orchestrator.submit(request("local:second"))

    assert len(backend.submit_calls) == 2


class RecordingAdmission:
    """Counts the records each admission adds, so a check-then-create split across two admissions shows."""

    def __init__(self) -> None:
        self.store: JsonJobRepository | None = None
        self.records_added: list[int] = []

    def __enter__(self) -> None:
        assert self.store is not None
        self._before = len(self.store.list())

    def __exit__(self, *_exc: object) -> None:
        assert self.store is not None
        self.records_added.append(len(self.store.list()) - self._before)


def test_submit_sizes_and_records_the_job_in_one_admission_so_a_racing_submit_sees_its_memory(tmp_path) -> None:
    admission = RecordingAdmission()
    orchestrator, store, _, _ = make_orchestrator(tmp_path, admission=admission)
    admission.store = store

    orchestrator.submit(request())

    assert admission.records_added == [1]


def test_an_output_its_store_already_holds_is_refused_by_dry_run_and_submit(tmp_path) -> None:
    orchestrator, store, backend, preflight = make_orchestrator(
        tmp_path, artifacts=FakeArtifactStore(taken_outputs={"local:output"})
    )

    with pytest.raises(OutputTaken, match="local:output"):
        orchestrator.dry_run(request())
    with pytest.raises(OutputTaken, match="local:output"):
        orchestrator.submit(request())

    assert store.list() == []
    assert backend.submit_calls == []
    assert preflight.calls == ["deterministic", "deterministic"]


def test_an_output_its_store_cannot_publish_is_a_preflight_error(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(
        tmp_path, artifacts=FakeArtifactStore(unpublishable_outputs={"local:output"})
    )

    with pytest.raises(PreflightError, match="local:output"):
        orchestrator.submit(request())

    assert store.list() == []
    assert backend.submit_calls == []


def test_a_free_output_is_checked_in_its_store_and_submitted(tmp_path) -> None:
    artifacts = FakeArtifactStore(taken_outputs={"local:other"})
    orchestrator, _, backend, _ = make_orchestrator(tmp_path, artifacts=artifacts)

    orchestrator.submit(request())

    assert artifacts.checked_outputs == ["local:output"]
    assert len(backend.submit_calls) == 1


@pytest.mark.parametrize(
    "state",
    [JobState.PENDING, JobState.SUBMITTED, JobState.RUNNING, JobState.PUBLISHING, JobState.PUBLISH_FAILED],
)
def test_an_output_a_job_may_still_publish_to_is_refused_naming_the_job(tmp_path, state: JobState) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    first = orchestrator.submit(request())
    store.save(first.model_copy(update={"state": state}), expected=first.state)

    with pytest.raises(OutputTaken, match=f"local:output.*{first.spec.job_id}"):
        orchestrator.submit(request())
    assert len(backend.submit_calls) == 1


@pytest.mark.parametrize(
    "state", [JobState.CANCELLING, JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED, JobState.UNKNOWN]
)
def test_a_job_that_can_no_longer_publish_leaves_the_output_to_its_store(tmp_path, state: JobState) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    first = orchestrator.submit(request())
    store.save(first.model_copy(update={"state": state}), expected=first.state)

    orchestrator.submit(request())

    assert len(backend.submit_calls) == 2


def test_a_job_on_another_backend_still_holds_the_same_output(tmp_path) -> None:
    orchestrator, store, _, _ = make_orchestrator(tmp_path)
    first = orchestrator.submit(request())
    store.save(
        first.model_copy(update={"spec": first.spec.model_copy(update={"backend": "other"})}), expected=first.state
    )

    with pytest.raises(OutputTaken):
        orchestrator.submit(request())


class StubPlanner:
    """Marks every spec it plans so the orchestrator is seen using the plan rather than the raw request."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    def plan(self, command, recipe, job_id, *, held=()):
        if self.error is not None:
            raise self.error
        spec = SubmissionPlanner(manifests=FixedManifests()).plan(command, recipe, job_id)
        planned = spec.hyperparams.model_copy(update={"steps": 30})
        return spec.model_copy(update={"hyperparams": planned, "runtime_timeout_seconds": 42})


def test_submit_preflights_renders_and_records_the_planned_spec(tmp_path) -> None:
    orchestrator, _, backend, preflight = make_orchestrator(tmp_path, planner=StubPlanner())

    record = orchestrator.submit(request())

    assert [spec.runtime_timeout_seconds for spec in preflight.specs] == [42, 42]
    assert record.rendered_argv == ("train", "--steps=30")
    assert record.spec.runtime_timeout_seconds == 42
    assert backend.submit_calls == [(record.spec.job_id, ("train", "--steps=30"))]


@pytest.mark.parametrize("error", [ValueError("timeout too long"), PreflightError("no split")])
def test_a_rejected_plan_persists_nothing_and_dispatches_nothing(tmp_path, error) -> None:
    orchestrator, store, backend, preflight = make_orchestrator(tmp_path, planner=StubPlanner(error))

    with pytest.raises(type(error)):
        orchestrator.submit(request())

    assert store.list() == []
    assert backend.submit_calls == []
    assert preflight.calls == []


def test_progress_parses_the_run_events_and_skips_untrusted_garbage(tmp_path) -> None:
    artifacts = FakeArtifactStore(
        lines=['{"event":"step","step":10,"loss":0.5,"lr":0.001}', "not json", '{"event":"eval","step":10,"loss":0.6}']
    )
    orchestrator, _, _, _ = make_orchestrator(tmp_path, artifacts=artifacts)
    record = orchestrator.submit(request())

    events = orchestrator.progress(record.spec.job_id)

    assert [(event.event, event.step, event.loss) for event in events] == [("step", 10, 0.5), ("eval", 10, 0.6)]


def test_progress_of_a_backend_without_a_run_store_is_empty(tmp_path) -> None:
    orchestrator, _, _, _ = make_orchestrator(tmp_path)
    record = orchestrator.submit(request())

    assert orchestrator.progress(record.spec.job_id) == []


def test_submit_failure_leaves_recoverable_pending_record(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    backend.fail_submit = True

    with pytest.raises(RuntimeError, match="submit failed"):
        orchestrator.submit(request())

    [record] = store.list()
    assert record.state is JobState.PENDING
    assert record.handle is None


def test_a_job_the_backend_never_submitted_fails_with_its_reason(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    backend.not_submitted = "launch document write denied"

    with pytest.raises(NotSubmitted, match="launch document write denied"):
        orchestrator.submit(request())

    [record] = store.list()
    assert (record.state, record.reason, record.handle) == (JobState.FAILED, "launch document write denied", None)


def test_reconcile_adopts_orphaned_handle_then_polls(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    backend.fail_submit = True
    with pytest.raises(RuntimeError):
        orchestrator.submit(request())
    [pending] = store.list()
    backend.fail_submit = False
    backend.found_handle = "recovered-handle"

    make_reconciler(store, backend).run_once()

    recovered = store.get(pending.spec.job_id)
    assert recovered.handle == "recovered-handle"
    assert recovered.state is JobState.RUNNING
    assert recovered.started_at is not None


def test_reconcile_never_moves_running_job_back_to_submitted(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    running = submitted.model_copy(update={"state": JobState.RUNNING})
    store.save(running, expected=submitted.state)
    backend.poll_result = BackendJobState(state="SUBMITTED", reason="backend queue detail")

    make_reconciler(store, backend).run_once()

    updated = store.get(running.spec.job_id)
    assert updated.state is JobState.RUNNING
    assert updated.reason == "backend queue detail"


def _pending_job(orchestrator, store, backend) -> str:
    backend.fail_submit = True
    with pytest.raises(RuntimeError):
        orchestrator.submit(request())
    backend.fail_submit = False
    [pending] = store.list()
    return pending.spec.job_id


def test_a_cancelled_pending_job_without_a_backend_job_settles_cancelled(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    job_id = _pending_job(orchestrator, store, backend)

    cancelling = orchestrator.cancel(job_id)
    make_reconciler(store, backend).run_once()

    assert cancelling.state is JobState.CANCELLING
    assert store.get(job_id).state is JobState.CANCELLED
    assert orchestrator.cancel(job_id) == store.get(job_id)
    assert backend.cancel_calls == []


def test_a_cancelled_pending_job_whose_backend_job_exists_is_stopped_then_cancelled(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    job_id = _pending_job(orchestrator, store, backend)
    orchestrator.cancel(job_id)
    backend.found_handle = "orphan"

    make_reconciler(store, backend).run_once()
    adopted = store.get(job_id)
    backend.poll_result = BackendJobState(state="FAILED", reason="killed")
    make_reconciler(store, backend).run_once()

    assert (adopted.state, adopted.handle) == (JobState.CANCELLING, "orphan")
    assert backend.cancel_calls == ["orphan"]
    assert store.get(job_id).state is JobState.CANCELLED


def test_a_cancel_landing_while_submit_runs_stops_the_job_submit_creates(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submit = backend.submit

    def submit_while_cancelled(spec, argv):
        handle = submit(spec, argv)
        orchestrator.cancel(spec.job_id)
        return handle

    backend.submit = submit_while_cancelled

    returned = orchestrator.submit(request())

    stored = store.get(returned.spec.job_id)
    assert (stored.state, stored.handle) == (JobState.CANCELLING, f"handle-{stored.spec.job_id}")
    assert returned == stored
    assert backend.cancel_calls == [stored.handle]


def test_a_submit_the_reconciler_settled_cancelled_mid_flight_stops_its_job(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submit = backend.submit

    def submit_while_cancel_settles(spec, argv):
        handle = submit(spec, argv)
        orchestrator.cancel(spec.job_id)
        make_reconciler(store, backend).run_once()
        return handle

    backend.submit = submit_while_cancel_settles

    returned = orchestrator.submit(request())

    assert (returned.state, returned.handle) == (JobState.CANCELLED, f"handle-{returned.spec.job_id}")
    assert store.get(returned.spec.job_id) == returned
    assert backend.cancel_calls == [returned.handle]


def test_a_submit_the_backend_refused_after_a_cancel_landed_still_settles_cancelled(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submit = backend.submit

    def refuse_after_cancel(spec, argv):
        submit(spec, argv)
        orchestrator.cancel(spec.job_id)
        raise NotSubmitted("queue disabled")

    backend.submit = refuse_after_cancel
    with pytest.raises(NotSubmitted):
        orchestrator.submit(request())
    [record] = store.list()
    make_reconciler(store, backend).run_once()

    assert store.get(record.spec.job_id).state is JobState.CANCELLED


def test_a_job_the_reconciler_adopts_while_submit_runs_is_not_cancelled(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submit = backend.submit

    def submit_while_adopted(spec, argv):
        handle = submit(spec, argv)
        backend.found_handle = handle
        make_reconciler(store, backend).run_once()
        return handle

    backend.submit = submit_while_adopted

    returned = orchestrator.submit(request())

    assert returned.state is JobState.RUNNING
    assert backend.cancel_calls == []


def test_a_reconcile_tick_never_overwrites_a_cancel_that_landed_during_its_poll(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    job_id = orchestrator.submit(request()).spec.job_id
    observer = RecordingObserver()

    def poll_while_cancelled(handle: str) -> BackendJobState:
        orchestrator.cancel(job_id)
        return BackendJobState(state="RUNNING")

    backend.poll = poll_while_cancelled
    make_reconciler(store, backend, observer=observer).run_once()

    assert store.get(job_id).state is JobState.CANCELLING
    assert observer.reconcile_failures == []


def test_a_cancel_racing_a_tick_cancels_the_state_the_tick_wrote(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    cancel = backend.cancel

    def cancel_while_tick_runs(handle: str, reason: str) -> None:
        cancel(handle, reason)
        if store.get(submitted.spec.job_id).state is JobState.SUBMITTED:
            make_reconciler(store, backend).run_once()

    backend.cancel = cancel_while_tick_runs

    cancelling = orchestrator.cancel(submitted.spec.job_id)

    assert cancelling.state is JobState.CANCELLING
    assert store.get(submitted.spec.job_id) == cancelling


@pytest.mark.parametrize("state", [JobState.PUBLISHING, JobState.PUBLISH_FAILED])
def test_cancelling_a_job_whose_trainer_exited_leaves_it_alone(tmp_path, state: JobState) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    store.save(submitted.model_copy(update={"state": state}), expected=submitted.state)

    assert orchestrator.cancel(submitted.spec.job_id).state is state
    assert backend.cancel_calls == []


def test_cancel_submitted_calls_backend_once(tmp_path) -> None:
    orchestrator, _, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())

    cancelling = orchestrator.cancel(submitted.spec.job_id)
    repeated = orchestrator.cancel(submitted.spec.job_id)

    assert cancelling.state is JobState.CANCELLING
    assert cancelling.reason == "cancelled: requested by an operator"
    assert repeated == cancelling
    assert backend.cancel_calls == [submitted.handle]
    assert backend.cancel_reasons == [cancelling.reason]


def test_publication_retry_is_explicit_and_does_not_resubmit(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    failed = submitted.model_copy(update={"state": JobState.PUBLISH_FAILED, "reason": "stage failed"})
    store.save(failed, expected=submitted.state)

    publishing = orchestrator.retry_publication(submitted.spec.job_id)

    assert publishing.state is JobState.PUBLISHING
    assert publishing.reason is None
    assert len(backend.submit_calls) == 1


def test_reconcile_publishes_highest_committed_checkpoint_after_run_complete(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    backend.poll_result = BackendJobState(state="SUCCEEDED")
    artifacts = FakeArtifactStore(
        checkpoints=[
            ProducedCheckpoint(step=10, path="/run/checkpoints/10"),
            ProducedCheckpoint(step=20, path="/run/checkpoints/20"),
        ]
    )

    make_reconciler(store, backend, artifacts=artifacts).run_once()

    completed = store.get(submitted.spec.job_id)
    assert completed.state is JobState.SUCCEEDED
    assert completed.output is not None
    assert completed.output.uri == submitted.spec.output.uri


def test_a_failed_job_reports_the_reason_its_trainer_recorded(tmp_path) -> None:
    artifacts = FakeArtifactStore(launch_failure="dataset_integrity: meta/info.json")
    orchestrator, store, backend, _ = make_orchestrator(tmp_path, artifacts=artifacts)
    submitted = orchestrator.submit(request())
    backend.poll_result = BackendJobState(state="FAILED", reason="container exited 3")

    make_reconciler(store, backend, artifacts=artifacts).run_once()

    failed = store.get(submitted.spec.job_id)
    assert (failed.state, failed.reason) == (JobState.FAILED, "dataset_integrity: meta/info.json")


def test_a_failed_job_without_a_recorded_reason_keeps_the_backend_reason(tmp_path) -> None:
    artifacts = FakeArtifactStore()
    orchestrator, store, backend, _ = make_orchestrator(tmp_path, artifacts=artifacts)
    submitted = orchestrator.submit(request())
    backend.poll_result = BackendJobState(state="FAILED", reason="container exited 1")

    make_reconciler(store, backend, artifacts=artifacts).run_once()

    assert store.get(submitted.spec.job_id).reason == "container exited 1"


def test_reconcile_marks_missing_artifact_store_as_publication_failure(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    backend.poll_result = BackendJobState(state="SUCCEEDED")

    make_reconciler(store, backend).run_once()

    failed = store.get(submitted.spec.job_id)
    assert failed.state is JobState.PUBLISH_FAILED
    assert failed.reason == "no artifact store configured for backend 'fake'"


def test_reconcile_keeps_missing_run_marker_unknown_and_publication_failure_retriable(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    first = orchestrator.submit(request())
    backend.poll_result = BackendJobState(state="SUCCEEDED")
    make_reconciler(store, backend, artifacts=FakeArtifactStore(complete=False)).run_once()
    assert store.get(first.spec.job_id).state is JobState.UNKNOWN

    second = orchestrator.submit(request())
    make_reconciler(store, backend, artifacts=FakeArtifactStore(fail_publish=True)).run_once()
    failed = store.get(second.spec.job_id)
    assert failed.state is JobState.PUBLISH_FAILED
    assert failed.reason == "publication unavailable"


@pytest.mark.parametrize(
    "artifacts",
    [
        FakeArtifactStore(publish_error=RuntimeError("S3 unavailable")),
        FakeArtifactStore(
            published_output=PublishedCheckpointRef(uri="local:wrong-output", manifest_digest="sha256:" + "f" * 64)
        ),
    ],
)
def test_reconcile_contains_publication_failures_and_rejects_wrong_output(tmp_path, artifacts) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    backend.poll_result = BackendJobState(state="SUCCEEDED")

    make_reconciler(store, backend, artifacts=artifacts).run_once()

    failed = store.get(submitted.spec.job_id)
    assert failed.state is JobState.PUBLISH_FAILED
    assert failed.reason


def test_reconcile_timeout_does_not_block_other_jobs(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    first = orchestrator.submit(request())
    second = orchestrator.submit(request("local:second"))

    class FirstPollTimesOut(ImmediateCallRunner):
        def call(self, function: Callable[..., Result], *args: object) -> Result:
            if function == backend.poll and args == (first.handle,):
                raise TimeoutError("poll exceeded deadline")
            return super().call(function, *args)

    observer = RecordingObserver()
    make_reconciler(store, backend, FirstPollTimesOut(), observer).run_once()

    assert store.get(second.spec.job_id).state is JobState.RUNNING
    assert observer.timeouts == [(first.spec.job_id, "fake", "poll exceeded deadline")]


def test_reconcile_backend_error_does_not_block_other_jobs(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    first = orchestrator.submit(request())
    second = orchestrator.submit(request("local:second"))

    class FirstPollErrors(ImmediateCallRunner):
        def call(self, function: Callable[..., Result], *args: object) -> Result:
            if function == backend.poll and args == (first.handle,):
                raise ConnectionError("could not connect to the endpoint")
            return super().call(function, *args)

    observer = RecordingObserver()
    make_reconciler(store, backend, FirstPollErrors(), observer).run_once()

    assert store.get(first.spec.job_id).state is JobState.SUBMITTED
    assert store.get(second.spec.job_id).state is JobState.RUNNING
    assert observer.reconcile_failures == [(first.spec.job_id, "fake", "could not connect to the endpoint")]


def test_reconcile_hands_a_publishing_job_to_its_worker_without_polling(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    publishing = orchestrator.submit(request())
    running = orchestrator.submit(request("local:second"))
    store.save(publishing.model_copy(update={"state": JobState.PUBLISHING}), expected=publishing.state)
    polled: list[str] = []
    backend.poll = lambda handle: polled.append(handle) or BackendJobState(state="RUNNING")
    publications = RecordingPublications(store)

    make_reconciler(store, backend, artifacts=FakeArtifactStore(), publications=publications).run_once()

    assert publications.scheduled == [(publishing.spec.job_id, JobState.PUBLISHING)]
    assert polled == [running.handle]
    assert store.get(running.spec.job_id).state is JobState.RUNNING


def test_reconcile_persists_publishing_before_scheduling_the_worker(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    backend.poll_result = BackendJobState(state="SUCCEEDED")
    publications = RecordingPublications(store)

    make_reconciler(store, backend, artifacts=FakeArtifactStore(), publications=publications).run_once()

    assert publications.scheduled == [(submitted.spec.job_id, JobState.PUBLISHING)]


def test_an_outage_only_delays_reconciliation_and_the_first_good_tick_advances(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    backend.poll_result = BackendJobState(state="SUCCEEDED")

    class ExpiredUntilRefreshed(ImmediateCallRunner):
        expired = True

        def call(self, function: Callable[..., Result], *args: object) -> Result:
            if self.expired:
                raise PermissionError("ExpiredTokenException: The security token included in the request is expired")
            return super().call(function, *args)

    calls = ExpiredUntilRefreshed()
    observer = RecordingObserver()
    reconciler = make_reconciler(store, backend, calls, observer, artifacts=FakeArtifactStore())

    reconciler.run_once()
    reconciler.run_once()
    assert store.get(submitted.spec.job_id).state is JobState.SUBMITTED
    assert len(observer.reconcile_failures) == 2
    assert "ExpiredTokenException" in observer.reconcile_failures[0][2]

    calls.expired = False
    reconciler.run_once()

    assert store.get(submitted.spec.job_id).state is JobState.SUCCEEDED


def _now_plus(offset: timedelta) -> Callable[[], datetime]:
    return lambda: datetime(2026, 9, 2, tzinfo=UTC) + offset


def test_reconcile_cancels_job_stuck_runnable_past_timeout(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    observer = RecordingObserver()

    reconciler = make_reconciler(
        store, backend, observer=observer, now=_now_plus(timedelta(seconds=600)), runnable_timeout_seconds=300
    )
    reconciler.run_once()

    cancelled = store.get(submitted.spec.job_id)
    assert cancelled.state is JobState.CANCELLING
    assert "runnable timeout" in cancelled.reason
    assert backend.cancel_calls == [submitted.handle]
    assert observer.runnable_timeouts == [(submitted.spec.job_id, "fake", 300)]


def test_reconcile_cancels_a_queued_job_the_backend_reports_it_can_never_place(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    observer = RecordingObserver()
    reason = "RUNNABLE: MISCONFIGURATION:JOB_RESOURCE_REQUIREMENT - no instance type fits"
    backend.poll_result = BackendJobState(state="SUBMITTED", reason=reason, unplaceable=True)

    make_reconciler(store, backend, observer=observer).run_once()

    cancelled = store.get(submitted.spec.job_id)
    assert cancelled.state is JobState.CANCELLING
    assert cancelled.reason == f"cancelled: the backend can never place it: {reason}"
    assert backend.cancel_calls == [submitted.handle]
    assert backend.cancel_reasons == [cancelled.reason]
    assert observer.unplaceable == [(submitted.spec.job_id, "fake", reason)]


def test_reconcile_keeps_the_cancel_reason_until_the_stopped_job_lands_cancelled(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    backend.poll_result = BackendJobState(state="SUBMITTED", reason="RUNNABLE: MISCONFIGURATION:x", unplaceable=True)
    reconciler = make_reconciler(store, backend)
    reconciler.run_once()
    why = store.get(submitted.spec.job_id).reason

    backend.poll_result = BackendJobState(state="SUBMITTED", reason="RUNNABLE: CAPACITY:y")
    reconciler.run_once()
    assert store.get(submitted.spec.job_id).reason == why

    backend.poll_result = BackendJobState(state="FAILED", reason="Essential container in task exited")
    reconciler.run_once()
    stopped = store.get(submitted.spec.job_id)
    assert stopped.state is JobState.CANCELLED
    assert stopped.reason == why


def test_reconcile_cancels_a_job_that_completed_before_its_cancel_landed(tmp_path) -> None:
    artifacts = FakeArtifactStore(complete=True)
    orchestrator, store, backend, _ = make_orchestrator(tmp_path, artifacts=artifacts)
    submitted = orchestrator.submit(request())
    cancelling = orchestrator.cancel(submitted.spec.job_id)
    backend.poll_result = BackendJobState(state="SUCCEEDED", reason="Essential container in task exited")
    observer = RecordingObserver()

    make_reconciler(store, backend, observer=observer, artifacts=artifacts).run_once()

    stopped = store.get(submitted.spec.job_id)
    assert (stopped.state, stopped.reason) == (JobState.CANCELLED, cancelling.reason)
    assert stopped.output is None
    assert observer.reconcile_failures == []


def test_reconcile_keeps_a_queued_job_that_waits_for_capacity(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    backend.poll_result = BackendJobState(state="SUBMITTED", reason="RUNNABLE: CAPACITY:INSUFFICIENT_INSTANCE_CAPACITY")

    make_reconciler(store, backend).run_once()

    assert store.get(submitted.spec.job_id).state is JobState.SUBMITTED
    assert backend.cancel_calls == []


def test_reconcile_leaves_recently_queued_job_alone(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())

    reconciler = make_reconciler(store, backend, now=_now_plus(timedelta(seconds=100)), runnable_timeout_seconds=300)
    reconciler.run_once()

    still_queued = store.get(submitted.spec.job_id)
    assert still_queued.state is JobState.RUNNING
    assert backend.cancel_calls == []


def test_reconcile_ignores_runnable_timeout_when_unset(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())

    make_reconciler(store, backend, now=_now_plus(timedelta(days=1))).run_once()

    unaffected = store.get(submitted.spec.job_id)
    assert unaffected.state is JobState.RUNNING
    assert backend.cancel_calls == []


def _running_job_on_a_backend_without_a_timer(tmp_path, *, smoke: bool = True):
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    backend.enforces_runtime_timeout = False
    job_id = orchestrator.submit(request().model_copy(update={"runtime_timeout_seconds": 3600})).spec.job_id
    make_reconciler(store, backend).run_once()
    _update_spec(store, job_id, smoke=smoke)
    assert store.get(job_id).state is JobState.RUNNING
    return store, backend, job_id


# A smoke needs a dataset inventory to plan, which these reconciler tests do without
def _update_spec(store: JsonJobRepository, job_id: str, **updates: object) -> None:
    record = store.get(job_id)
    store.save(record.model_copy(update={"spec": record.spec.model_copy(update=updates)}), expected=record.state)


def test_reconcile_stops_a_smoke_running_past_a_cap_its_backend_does_not_enforce(tmp_path) -> None:
    store, backend, job_id = _running_job_on_a_backend_without_a_timer(tmp_path)
    observer = RecordingObserver()

    make_reconciler(store, backend, observer=observer, now=_now_plus(timedelta(seconds=3600))).run_once()

    failed = store.get(job_id)
    assert (failed.state, failed.reason) == (JobState.FAILED, "exceeded runtime cap of 3600s")
    assert backend.cancel_calls == [failed.handle]
    assert observer.runtime_timeouts == [(job_id, "fake", 3600)]


def test_reconcile_leaves_a_job_within_its_cap_running(tmp_path) -> None:
    store, backend, job_id = _running_job_on_a_backend_without_a_timer(tmp_path)

    make_reconciler(store, backend, now=_now_plus(timedelta(seconds=3599))).run_once()

    assert store.get(job_id).state is JobState.RUNNING
    assert backend.cancel_calls == []


def test_reconcile_lets_a_job_that_already_exited_past_its_cap_finish_normally(tmp_path) -> None:
    store, backend, job_id = _running_job_on_a_backend_without_a_timer(tmp_path)
    backend.poll_result = BackendJobState(state="FAILED", reason="container exited 1")

    make_reconciler(store, backend, now=_now_plus(timedelta(days=1))).run_once()

    assert store.get(job_id).reason == "container exited 1"
    assert backend.cancel_calls == []


def test_reconcile_lets_a_full_run_outlive_a_cap_its_backend_does_not_enforce(tmp_path) -> None:
    store, backend, job_id = _running_job_on_a_backend_without_a_timer(tmp_path, smoke=False)

    make_reconciler(store, backend, now=_now_plus(timedelta(days=2))).run_once()

    assert store.get(job_id).state is JobState.RUNNING
    assert backend.cancel_calls == []


def test_reconcile_never_caps_an_uncapped_job(tmp_path) -> None:
    store, backend, job_id = _running_job_on_a_backend_without_a_timer(tmp_path)
    _update_spec(store, job_id, runtime_timeout_seconds=None)

    make_reconciler(store, backend, now=_now_plus(timedelta(days=30))).run_once()

    assert store.get(job_id).state is JobState.RUNNING
    assert backend.cancel_calls == []


def test_reconcile_leaves_the_cap_to_a_backend_that_enforces_it(tmp_path) -> None:
    store, backend, job_id = _running_job_on_a_backend_without_a_timer(tmp_path)
    backend.enforces_runtime_timeout = True

    make_reconciler(store, backend, now=_now_plus(timedelta(days=1))).run_once()

    assert store.get(job_id).state is JobState.RUNNING
    assert backend.cancel_calls == []


def test_reconcile_does_not_cancel_job_that_already_started_running(tmp_path) -> None:
    orchestrator, store, backend, _ = make_orchestrator(tmp_path)
    submitted = orchestrator.submit(request())
    make_reconciler(store, backend, runnable_timeout_seconds=300).run_once()
    running = store.get(submitted.spec.job_id)
    assert running.state is JobState.RUNNING
    requeued = running.model_copy(update={"state": JobState.SUBMITTED})
    store.save(requeued, expected=running.state)

    reconciler = make_reconciler(store, backend, now=_now_plus(timedelta(days=1)), runnable_timeout_seconds=300)
    reconciler.run_once()

    assert backend.cancel_calls == []

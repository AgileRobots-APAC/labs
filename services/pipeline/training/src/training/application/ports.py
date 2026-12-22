from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pipeline_artifacts.dataset_structure import DatasetInventory
from pipeline_artifacts.manifest import CheckpointManifest, ManifestFile
from pydantic import BaseModel

from training.domain.models import (
    BackendJobState,
    CheckpointRef,
    HubModelSource,
    JobRecord,
    JobSpec,
    JobState,
    LogPage,
    PolicyContractSnapshot,
    ProducedCheckpoint,
    PublishedCheckpointRef,
    StockModelStatus,
)

Result = TypeVar("Result")


class JobRepository(Protocol):
    def create(self, record: JobRecord) -> None: ...

    # Raises StaleJobRecord unless the stored state is still `expected`, so a write never overtakes another
    def save(self, record: JobRecord, *, expected: JobState) -> None: ...

    def get(self, job_id: str) -> JobRecord: ...

    def list(self) -> list[JobRecord]: ...


class TrainingBackend(Protocol):
    name: str
    # False: the reconciler fails an overrun job once cancel returns, so cancel must have stopped it
    enforces_runtime_timeout: bool

    # Raises PreflightError for a job this backend would refuse, before its record exists
    def check_submittable(self, spec: JobSpec) -> None: ...

    # Raises NotSubmitted only when no backend job can exist; any other error leaves the record to recovery
    def submit(self, spec: JobSpec, argv: list[str]) -> str: ...

    def poll(self, handle: str) -> BackendJobState: ...

    # reason is the job record's, so the backend can show the same one
    def cancel(self, handle: str, reason: str) -> None: ...

    def logs(self, handle: str, cursor: str | None) -> LogPage: ...

    def find_by_job_id(self, job_id: str) -> str | None: ...


class Recipe(Protocol):
    @property
    def default_hyperparams(self) -> dict[str, Any]: ...

    @property
    def expected_contract_digest(self) -> str | None: ...

    @property
    def hyperparameter_model(self) -> type[BaseModel]: ...

    @property
    def stock_base_checkpoint(self) -> CheckpointRef | None: ...

    @property
    def stock_base_source(self) -> HubModelSource | None: ...

    @property
    def recipe_id(self) -> str: ...

    @property
    def supported_backends(self) -> frozenset[str]: ...

    @property
    def smoke_hyperparams(self) -> Mapping[str, Any]: ...

    # None when the recipe's trainer cannot be limited to a subset of episodes
    @property
    def smoke_episodes_per_task(self) -> int: ...

    # None when the recipe reads no lerobot dataset, which skips the structural check
    @property
    def required_codebase_version(self) -> str: ...

    @property
    def trainer_version(self) -> str: ...

    def render(self, spec: JobSpec) -> list[str]: ...


class PublicationProgress(Protocol):
    # Once, with the payload size, before the first object is copied
    def started(self, total_bytes: int) -> None: ...

    # Stores call it one at a time, possibly from a transfer thread
    def transferred(self, byte_count: int) -> None: ...

    # Raising abandons the publication at this object boundary
    def object_copied(self) -> None: ...


class ArtifactStore(Protocol):
    def committed_checkpoints(self, spec: JobSpec) -> list[ProducedCheckpoint]: ...

    def run_complete(self, spec: JobSpec) -> bool: ...

    # Set by a trainer that refused to start, e.g. on a dataset integrity failure
    def failure_reason(self, spec: JobSpec) -> str | None: ...

    # As last synced from the trainer: live locally, as of the latest checkpoint or exit on AWS Batch
    def progress_lines(self, spec: JobSpec) -> list[str]: ...

    # As the trainer inventoried them at commit, checked against the stored sizes
    def checkpoint_files(self, spec: JobSpec, produced: ProducedCheckpoint) -> tuple[ManifestFile, ...]: ...

    # Anything at the output, published, claimed or foreign, makes publication fail; ValueError if unpublishable
    def output_taken(self, spec: JobSpec) -> bool: ...

    # Create-if-absent: a destination claimed under a different manifest raises PublicationDestinationOwned
    def publish_checkpoint(
        self,
        spec: JobSpec,
        produced: ProducedCheckpoint,
        manifest: CheckpointManifest,
        progress: PublicationProgress,
    ) -> PublishedCheckpointRef: ...


class StockModelStager(Protocol):
    def list(self) -> list[StockModelStatus]: ...

    def status(self, recipe_id: str) -> StockModelStatus: ...

    def stage(self, recipe_id: str) -> StockModelStatus: ...


class DatasetStatsReader(Protocol):
    def has_quantile_stats(self, dataset_uri: str) -> bool: ...


@dataclass(frozen=True)
class ManifestedDataset:
    manifest_digest: str
    contract: PolicyContractSnapshot
    policy_interface_digest: str
    policy_type: str


class DatasetManifestReader(Protocol):
    def read(self, dataset_uri: str) -> ManifestedDataset: ...


class DatasetInventoryReader(Protocol):
    def read(self, dataset_uri: str) -> DatasetInventory: ...


class ImagePinner(Protocol):
    def pin(self, image: str) -> str: ...


class PreflightCheck(Protocol):
    def validate(self, spec: JobSpec, recipe: Recipe) -> None: ...


class PreflightChecks(Protocol):
    def run_deterministic(self, spec: JobSpec, recipe: Recipe) -> None: ...

    def run_environmental(self, spec: JobSpec, recipe: Recipe) -> None: ...


class CallRunner(Protocol):
    def call(self, function: Callable[..., Result], *args: object) -> Result: ...


class PublicationScheduler(Protocol):
    # No-op while that job's previous publication still runs
    def schedule(self, job_id: str) -> None: ...


class ReconciliationObserver(Protocol):
    def timed_out(self, job_id: str, backend: str, operation: str) -> None: ...

    def runnable_timeout_exceeded(self, job_id: str, backend: str, timeout_seconds: int) -> None: ...

    def runtime_timeout_exceeded(self, job_id: str, backend: str, timeout_seconds: int) -> None: ...

    def reconcile_failed(self, job_id: str, backend: str, error: str) -> None: ...

    def unplaceable_cancelled(self, job_id: str, backend: str, reason: str) -> None: ...

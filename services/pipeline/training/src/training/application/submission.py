from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from pipeline_artifacts.dataset_structure import DatasetInventory
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from training.application.errors import InvalidJobSpec, PreflightError
from training.application.ports import DatasetInventoryReader, DatasetManifestReader, ImagePinner, Recipe
from training.application.resources import MemoryHold, ResourceLimits
from training.application.smoke import smoke_episodes, smoke_output
from training.application.split import assign_split, listed_episodes
from training.domain.models import (
    CheckpointRef,
    ComputeResources,
    DatasetRef,
    DatasetSplit,
    HyperParams,
    JobSpec,
    JobTracking,
    PolicyContractSnapshot,
    ResourceRequest,
    SplitRequest,
    StoredDatasetRef,
    TrackingRequest,
)


class SubmitJob(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    recipe_id: str
    backend: str
    dataset: DatasetRef
    dataset_quantile_stats: bool = False
    base_checkpoint: CheckpointRef | None = None
    output: CheckpointRef
    hyperparams: HyperParams
    # frozen from the dataset manifest when the recipe reads a lerobot dataset; a different one is refused
    contract: PolicyContractSnapshot | None = None
    image_digest: str
    owner: str
    resources: ResourceRequest = Field(default_factory=ResourceRequest)
    runtime_timeout_seconds: int | None = Field(default=None, ge=1)
    smoke: bool = False
    allow_contract_mismatch: bool = False
    tracking: TrackingRequest | None = None
    split: SplitRequest | None = None


@dataclass(frozen=True)
class RuntimeLimits:
    default_seconds: int = 86400
    maximum_seconds: int = 172800
    smoke_maximum_seconds: int = 3600
    # Off where the station is already paid for: a wall clock would only cut a useful long run short
    caps_full_runs: bool = True

    def resolve(self, requested: int | None, *, smoke: bool) -> int | None:
        if not self.caps_full_runs:
            if requested is not None:
                raise PreflightError("this backend takes no runtime_timeout_seconds: only its smoke runs are capped")
            return self.smoke_maximum_seconds if smoke else None
        timeout = self.default_seconds if requested is None else requested
        if timeout > self.maximum_seconds:
            raise PreflightError(f"runtime timeout {timeout} exceeds deployment maximum {self.maximum_seconds}")
        # A smoke derives from the full-run request, whose timeout is sized for the full run
        return min(timeout, self.smoke_maximum_seconds) if smoke else timeout


@dataclass(frozen=True)
class _EpisodeSource:
    inventory: DatasetInventory
    split: DatasetSplit | None


class SubmissionPlanner:
    """Derives the exact JobSpec a submission runs: timeout, base checkpoint, split, episodes and smoke caps."""

    def __init__(
        self,
        runtime_limits: Mapping[str, RuntimeLimits] = MappingProxyType({}),
        datasets: DatasetInventoryReader | None = None,
        smoke_output_roots: Mapping[str, str] = MappingProxyType({}),
        image_pinners: Mapping[str, ImagePinner] = MappingProxyType({}),
        manifests: DatasetManifestReader | None = None,
        resource_limits: Mapping[str, ResourceLimits] = MappingProxyType({}),
    ) -> None:
        self._runtime_limits = runtime_limits
        self._datasets = datasets
        self._smoke_output_roots = smoke_output_roots
        # Keyed by backend; a pinned spec records the image that actually runs, not a tag that can move
        self._image_pinners = image_pinners
        self._manifests = manifests
        self._resource_limits = resource_limits

    def plan(self, command: SubmitJob, recipe: Recipe, job_id: str, *, held: Sequence[MemoryHold] = ()) -> JobSpec:
        if not isinstance(command.hyperparams, recipe.hyperparameter_model):
            raise PreflightError(f"hyperparams are for {command.hyperparams.policy}, not recipe {recipe.recipe_id}")
        limits = self._runtime_limits.get(command.backend, RuntimeLimits())
        runtime_timeout_seconds = limits.resolve(command.runtime_timeout_seconds, smoke=command.smoke)
        fields = command.model_dump(exclude={"owner", "base_checkpoint", "runtime_timeout_seconds", "split"})
        fields |= self._dataset_identity(command, recipe)
        fields["resources"] = self._resources(command, held)
        if command.tracking is not None:
            fields["tracking"] = JobTracking(
                project=command.tracking.project,
                run_name=f"{command.tracking.run_name or recipe.recipe_id}-{job_id}",
            )
        pinner = self._image_pinners.get(command.backend)
        if pinner is not None:
            fields["image_digest"] = pinner.pin(command.image_digest)
        episodes = self._episode_source(command)
        if episodes is not None and episodes.split is not None:
            fields |= {"split": episodes.split, "episodes": listed_episodes(episodes.split)}
        if command.smoke:
            fields |= self._smoke_fields(command, recipe, job_id, episodes)
        try:
            return JobSpec(
                job_id=job_id,
                base_checkpoint=command.base_checkpoint or recipe.stock_base_checkpoint,
                runtime_timeout_seconds=runtime_timeout_seconds,
                trainer_version=recipe.trainer_version,
                **fields,
            )
        except ValidationError as error:
            raise InvalidJobSpec(error) from error

    def _resources(self, command: SubmitJob, held: Sequence[MemoryHold]) -> ComputeResources:
        limits = self._resource_limits.get(command.backend)
        if limits is None:
            return ComputeResources(**command.resources.model_dump(exclude_none=True))
        return limits.resolve(command.resources, held)

    def _dataset_identity(self, command: SubmitJob, recipe: Recipe) -> dict[str, object]:
        # A dataset trains only when manifested
        if self._manifests is None:
            raise PreflightError("training on a lerobot dataset requires a dataset manifest reader")
        manifested = self._manifests.read(command.dataset.uri)
        pinned = command.dataset.manifest_digest
        if pinned is not None and pinned != manifested.manifest_digest:
            raise PreflightError(
                f"dataset {command.dataset.uri} changed: pinned {pinned}, "
                f"its manifest is now {manifested.manifest_digest}"
            )
        # Recipe ids are inference policy types, so a mismatch would train a checkpoint inference refuses to load
        if manifested.policy_type != recipe.recipe_id:
            raise PreflightError(
                f"dataset {command.dataset.uri} was built for {manifested.policy_type}, not {recipe.recipe_id}"
            )
        if command.contract is not None and command.contract.digest != manifested.contract.digest:
            raise PreflightError(
                f"submitted contract {command.contract.digest} does not match "
                f"the dataset manifest's {manifested.contract.digest}"
            )
        return {
            "dataset": StoredDatasetRef(uri=command.dataset.uri, manifest_digest=manifested.manifest_digest),
            "contract": manifested.contract,
            "policy_interface_digest": manifested.policy_interface_digest,
        }

    def _episode_source(self, command: SubmitJob) -> _EpisodeSource | None:
        if command.split is None and not command.smoke:
            return None
        inventory = self._inventory(command.dataset)
        split = assign_split(inventory.episodes, command.split) if command.split is not None else None
        return _EpisodeSource(inventory, split)

    def _smoke_fields(
        self, command: SubmitJob, recipe: Recipe, job_id: str, episodes: _EpisodeSource | None
    ) -> dict[str, object]:
        """A smoke run is the full request with capped steps and episodes and a disposable output."""
        hyperparams = command.hyperparams.model_dump(mode="python") | dict(recipe.smoke_hyperparams)
        if hyperparams.get("eval_steps"):
            # One eval pass at the end is enough to prove the eval path under DDP
            hyperparams["eval_steps"] = hyperparams["steps"]
        fields: dict[str, object] = {
            "hyperparams": hyperparams,
            "output": smoke_output(command.output, job_id, self._smoke_output_roots),
        }
        if episodes is not None:
            fields["episodes"] = smoke_episodes(
                episodes.inventory.episodes,
                minimum_per_task=recipe.smoke_episodes_per_task,
                frames_needed=int(hyperparams.get("batch_size", 1)) * command.resources.gpu_count,
                split=episodes.split,
            )
        return fields

    def _inventory(self, dataset: DatasetRef) -> DatasetInventory:
        if self._datasets is None:
            raise PreflightError("selecting episodes requires a dataset inventory reader")
        return self._datasets.read(dataset.uri)

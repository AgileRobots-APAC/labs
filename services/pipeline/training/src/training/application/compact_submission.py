from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from pipeline_artifacts.refs import CompactRef
from pydantic import ValidationError

from training.application.errors import InvalidJobSpec, PreflightError, UnknownRecipe
from training.application.ports import DatasetStatsReader, Recipe
from training.application.submission import SubmitJob
from training.domain.models import CompactSubmitJob


@dataclass(frozen=True)
class BackendDefaults:
    output_root: str  # `local:` or `s3:<bucket>/<published-prefix>/`
    image: str | None = None
    base_checkpoints: Mapping[str, str] = field(default_factory=dict)  # keyed by recipe id


class CompactSubmissionResolver:
    """Resolves a compact request into a strict SubmitJob; the planner then freezes the contract from the manifest"""

    def __init__(
        self,
        backend: str,
        recipes: Mapping[str, Recipe],
        datasets: DatasetStatsReader,
        defaults: BackendDefaults,
    ) -> None:
        self._backend = backend
        self._recipes = recipes
        self._datasets = datasets
        self._defaults = defaults

    @property
    def backend(self) -> str:
        return self._backend

    def resolve(self, command: CompactSubmitJob) -> SubmitJob:
        try:
            recipe = self._recipes[command.recipe_id]
        except KeyError:
            raise UnknownRecipe(command.recipe_id) from None
        try:
            dataset = CompactRef.parse(command.dataset, "dataset")
        except ValueError as error:
            raise PreflightError(str(error)) from error
        dataset_quantile_stats = self._datasets.has_quantile_stats(dataset.uri)
        image = command.image_digest or self._defaults.image
        base_checkpoint = command.base_checkpoint or self._defaults.base_checkpoints.get(command.recipe_id)
        if image is None:
            raise PreflightError(f"image_digest is required: backend {self._backend} has no default trainer image")
        try:
            hyperparams = recipe.hyperparameter_model.model_validate(recipe.default_hyperparams | command.hyperparams)
            return SubmitJob.model_validate(
                {
                    "recipe_id": command.recipe_id,
                    "backend": self._backend,
                    "dataset": {"type": "stored", "uri": dataset.uri, "manifest_digest": dataset.manifest_digest},
                    "dataset_quantile_stats": dataset_quantile_stats,
                    "base_checkpoint": {"uri": base_checkpoint} if base_checkpoint else None,
                    "output": {"uri": self._qualified_output(command.output)},
                    "hyperparams": hyperparams.model_dump(mode="python"),
                    "image_digest": image,
                    "owner": command.owner,
                    "resources": command.resources,
                    "runtime_timeout_seconds": command.runtime_timeout_seconds,
                    "smoke": command.smoke,
                    "allow_contract_mismatch": command.allow_contract_mismatch,
                    "tracking": command.tracking,
                    "split": command.split,
                }
            )
        except ValidationError as error:
            raise InvalidJobSpec(error) from error

    def _qualified_output(self, output: str) -> str:
        return output if ":" in output else f"{self._defaults.output_root}{output}"

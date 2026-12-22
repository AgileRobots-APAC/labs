from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

from pipeline_artifacts import hub_model_is_staged, stage_hub_model
from pipeline_artifacts.manifest import PUBLICATION_COMPLETE_MARKER
from pipeline_artifacts.refs import parse_ref

from training.adapters.local_paths import is_loadable_checkpoint, parse_local_uri
from training.application.errors import PreflightError, StockModelUnavailable, UnknownRecipe
from training.application.ports import Recipe
from training.domain.models import HubModelSource, JobSpec, ModelStageState, StockModelStatus

StageHubModel = Callable[[str, str, str | Path], Path]


class LocalStockModelStager:
    def __init__(
        self,
        artifacts_root: Path,
        recipes: Mapping[str, Recipe],
        stage_model: StageHubModel = stage_hub_model,
    ) -> None:
        self._artifacts_root = artifacts_root
        self._recipes = recipes
        self._stage_model = stage_model
        self._statuses: dict[str, StockModelStatus] = {}
        self._lock = threading.Lock()

    def list(self) -> list[StockModelStatus]:
        return [self.status(recipe.recipe_id) for recipe in self._recipes.values() if recipe.stock_base_source]

    def status(self, recipe_id: str) -> StockModelStatus:
        recipe, source, destination = self._model(recipe_id)
        with self._lock:
            current = self._statuses.get(recipe_id)
        if current is not None and current.state in {ModelStageState.STAGING, ModelStageState.ERROR}:
            return current
        state = ModelStageState.READY if self._is_ready(destination, source) else ModelStageState.MISSING
        return self._status(recipe, source, state)

    def stage(self, recipe_id: str) -> StockModelStatus:
        recipe, source, destination = self._model(recipe_id)
        with self._lock:
            current = self._statuses.get(recipe_id)
            if current is not None and current.state is ModelStageState.STAGING:
                return current
            if self._is_ready(destination, source):
                ready = self._status(recipe, source, ModelStageState.READY)
                self._statuses[recipe_id] = ready
                return ready
            staging = self._status(recipe, source, ModelStageState.STAGING)
            self._statuses[recipe_id] = staging
        threading.Thread(
            target=self._run,
            args=(recipe, source, destination),
            daemon=True,
            name=f"stage-stock-model:{recipe_id}",
        ).start()
        return staging

    def _run(self, recipe: Recipe, source: HubModelSource, destination: Path) -> None:
        try:
            self._stage_model(source.repo_id, source.revision, destination)
            status = self._status(recipe, source, ModelStageState.READY)
        except Exception as error:
            status = self._status(recipe, source, ModelStageState.ERROR, str(error))
        with self._lock:
            self._statuses[recipe.recipe_id] = status

    def _model(self, recipe_id: str) -> tuple[Recipe, HubModelSource, Path]:
        try:
            recipe = self._recipes[recipe_id]
        except KeyError as error:
            raise UnknownRecipe(recipe_id) from error
        source = recipe.stock_base_source
        checkpoint = recipe.stock_base_checkpoint
        if source is None or checkpoint is None:
            raise StockModelUnavailable(f"recipe {recipe_id} has no downloadable stock model")
        try:
            relative = parse_local_uri(checkpoint.uri)
        except ValueError as error:
            raise StockModelUnavailable(f"recipe {recipe_id} stock checkpoint must use a local URI") from error
        return recipe, source, self._artifacts_root / recipe_id / relative

    @staticmethod
    def _is_ready(destination: Path, source: HubModelSource) -> bool:
        return (destination / PUBLICATION_COMPLETE_MARKER).is_file() or hub_model_is_staged(
            destination, source.repo_id, source.revision
        )

    @staticmethod
    def _status(
        recipe: Recipe,
        source: HubModelSource,
        state: ModelStageState,
        message: str | None = None,
    ) -> StockModelStatus:
        checkpoint = recipe.stock_base_checkpoint
        if checkpoint is None:
            raise StockModelUnavailable(f"recipe {recipe.recipe_id} has no stock checkpoint")
        return StockModelStatus(
            recipe_id=recipe.recipe_id,
            checkpoint_uri=checkpoint.uri,
            repo_id=source.repo_id,
            revision=source.revision,
            state=state,
            message=message,
        )


class LocalBaseCheckpointCheck:
    def __init__(self, artifacts_root: Path) -> None:
        self._artifacts_root = artifacts_root

    def validate(self, spec: JobSpec, recipe: Recipe) -> None:
        if spec.backend != "local" or spec.base_checkpoint is None:
            return
        if parse_ref(spec.base_checkpoint.uri).scheme != "local":
            return
        try:
            relative = parse_local_uri(spec.base_checkpoint.uri)
        except ValueError as error:
            raise PreflightError(
                f"local backend requires a local base checkpoint: {spec.base_checkpoint.uri}"
            ) from error
        path = self._artifacts_root / spec.recipe_id / relative
        if spec.base_checkpoint == recipe.stock_base_checkpoint and recipe.stock_base_source is not None:
            source = recipe.stock_base_source
            if (path / PUBLICATION_COMPLETE_MARKER).is_file() or hub_model_is_staged(
                path, source.repo_id, source.revision
            ):
                return
            raise PreflightError(
                f"stock base model for {spec.recipe_id!r} is not staged; run: labs-train models fetch {spec.recipe_id}"
            )
        if is_loadable_checkpoint(path):
            return
        raise PreflightError(f"base checkpoint is not staged or published: {path}")


class EmbodimentTagCheck:
    # Gr00t recipe never overrides GrootConfig's default embodiment_tag, so "new_embodiment" is
    # what actually resolves at train time; a checkpoint that ships a mapping without that key falls
    # back to embodiment id 0's category weights
    _RESOLVED_TAG = "new_embodiment"

    def __init__(self, artifacts_root: Path) -> None:
        self._artifacts_root = artifacts_root

    def validate(self, spec: JobSpec, recipe: Recipe) -> None:
        if spec.recipe_id != "gr00t" or spec.backend != "local" or spec.base_checkpoint is None:
            return
        if parse_ref(spec.base_checkpoint.uri).scheme != "local":
            return
        try:
            relative = parse_local_uri(spec.base_checkpoint.uri)
        except ValueError:
            return
        mapping_path = self._artifacts_root / spec.recipe_id / relative / "embodiment_id.json"
        if not mapping_path.is_file():
            return
        mapping = json.loads(mapping_path.read_text())
        if self._RESOLVED_TAG not in mapping:
            raise PreflightError(
                f"Suggestion: add {self._RESOLVED_TAG!r} to the existing file {mapping_path} "
                f'(it is a JSON map of name -> number; add a line like "{self._RESOLVED_TAG}": <n>, '
                "using a number not already in the file). Without it, training would start from "
                "the weights of embodiment 0, a different robot, instead of a slot of its own. "
                "Adding the entry edits this checkpoint in place and applies to every job using it"
            )

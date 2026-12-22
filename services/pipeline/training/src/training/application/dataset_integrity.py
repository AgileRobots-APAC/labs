from __future__ import annotations

from pipeline_artifacts.dataset_structure import dataset_violations

from training.application.errors import PreflightError
from training.application.ports import DatasetInventoryReader, Recipe
from training.domain.models import JobSpec


class DatasetStructureCheck:
    """Rejects a dataset whose metadata disagrees with itself before any GPU time is spent"""

    def __init__(self, datasets: DatasetInventoryReader) -> None:
        self._datasets = datasets

    def validate(self, spec: JobSpec, recipe: Recipe) -> None:
        inventory = self._datasets.read(spec.dataset.uri)
        # No modality spans: the manifest's contract was checked against this meta when it was built or imported
        violations = dataset_violations(inventory, {}, codebase_version=recipe.required_codebase_version)
        if violations:
            raise PreflightError(f"dataset {spec.dataset.uri} failed structural checks: {'; '.join(violations)}")

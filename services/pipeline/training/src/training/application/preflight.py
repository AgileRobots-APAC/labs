from typing import ClassVar

from pipeline_artifacts.manifest import content_digest
from pipeline_artifacts.refs import parse_ref

from training.application.errors import PreflightError
from training.application.ports import PreflightCheck, Recipe
from training.domain.models import JobSpec


class BackendCapabilityCheck:
    def validate(self, spec: JobSpec, recipe: Recipe) -> None:
        if spec.backend not in recipe.supported_backends:
            supported = sorted(recipe.supported_backends)
            raise PreflightError(f"recipe {spec.recipe_id} supports {supported}, got {spec.backend}")


class ArtifactSchemeCheck:
    _SUPPORTED_SCHEMES: ClassVar[dict[str, frozenset[str]]] = {
        "aws_batch": frozenset({"s3"}),
        "local": frozenset({"local", "s3"}),
    }

    def validate(self, spec: JobSpec, recipe: Recipe) -> None:
        supported = self._SUPPORTED_SCHEMES.get(spec.backend)
        if supported is None:
            return
        self._validate_role(spec.backend, "dataset", spec.dataset.uri, supported)
        if spec.base_checkpoint is not None:
            self._validate_role(spec.backend, "base checkpoint", spec.base_checkpoint.uri, supported)
        self._validate_role(spec.backend, "output", spec.output.uri, supported)

    @staticmethod
    def _validate_role(backend: str, role: str, uri: str, supported: frozenset[str]) -> None:
        scheme = parse_ref(uri).scheme
        if scheme not in supported:
            raise PreflightError(f"{backend} {role} requires one of {sorted(supported)}, got {scheme}")


class ContractCompatibilityCheck:
    def validate(self, spec: JobSpec, recipe: Recipe) -> None:
        actual_digest = content_digest(spec.contract.content)
        if spec.contract.digest != actual_digest:
            raise PreflightError(
                f"frozen dataset contract digest is {spec.contract.digest}, canonical content is {actual_digest}"
            )

        expected_digest = recipe.expected_contract_digest
        if expected_digest is not None and expected_digest != actual_digest and not spec.allow_contract_mismatch:
            raise PreflightError(f"recipe {spec.recipe_id} expects contract {expected_digest}, got {actual_digest}")


class Preflight:
    def __init__(
        self,
        deterministic_checks: tuple[PreflightCheck, ...] | None = None,
        environmental_checks: tuple[PreflightCheck, ...] = (),
    ) -> None:
        self._deterministic_checks = (
            deterministic_checks
            if deterministic_checks is not None
            else (BackendCapabilityCheck(), ArtifactSchemeCheck(), ContractCompatibilityCheck())
        )
        self._environmental_checks = environmental_checks

    def run_deterministic(self, spec: JobSpec, recipe: Recipe) -> None:
        for check in self._deterministic_checks:
            check.validate(spec, recipe)

    def run_environmental(self, spec: JobSpec, recipe: Recipe) -> None:
        for check in self._environmental_checks:
            check.validate(spec, recipe)

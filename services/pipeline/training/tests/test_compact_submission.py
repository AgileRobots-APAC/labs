import pytest
from pydantic import ValidationError

from training.application.compact_submission import BackendDefaults, CompactSubmissionResolver
from training.application.errors import InvalidJobSpec, PreflightError
from training.domain.models import CompactSubmitJob
from training.recipes.lerobot import LeRobotRecipe


class FakeDatasetResolver:
    def __init__(self, *, quantile_stats: bool = False) -> None:
        self._quantile_stats = quantile_stats

    def has_quantile_stats(self, dataset_uri: str) -> bool:
        return self._quantile_stats


DEFAULTS = {
    "local": BackendDefaults(output_root="local:", image="labs-lerobot-train:local"),
    "aws_batch": BackendDefaults(output_root="s3:bucket/published/"),
}


def request(**overrides: object) -> CompactSubmitJob:
    values: dict[str, object] = {
        "recipe_id": "gr00t",
        "dataset": "test-dataset",
        "output": "test-output",
        "image_digest": "labs-lerobot-train@sha256:image",
        "owner": "operator",
        "hyperparams": {"steps": 5000},
    }
    return CompactSubmitJob.model_validate(values | overrides)


@pytest.mark.parametrize("backend", ["local", "aws_batch"])
def test_resolver_leaves_the_contract_to_the_dataset_manifest_and_merges_typed_recipe_defaults(backend: str) -> None:
    recipe = LeRobotRecipe.gr00t()
    datasets = FakeDatasetResolver()

    resolved = CompactSubmissionResolver(backend, {"gr00t": recipe}, datasets, DEFAULTS[backend]).resolve(request())

    assert resolved.backend == backend
    assert resolved.dataset.uri == "test-dataset"
    assert resolved.contract is None
    assert resolved.hyperparams.model_dump() == recipe.default_hyperparams | {"steps": 5000}


@pytest.mark.parametrize("backend", ["local", "aws_batch"])
def test_resolver_forwards_dataset_quantile_stats(backend: str) -> None:
    resolver = CompactSubmissionResolver(
        backend, {"gr00t": LeRobotRecipe.gr00t()}, FakeDatasetResolver(quantile_stats=True), DEFAULTS[backend]
    )

    resolved = resolver.resolve(request())

    assert resolved.dataset_quantile_stats is True


def test_a_caller_dataset_digest_is_rejected_because_the_manifest_pins_identity() -> None:
    with pytest.raises(ValidationError, match="dataset_digest"):
        request(dataset_digest="sha256:dataset")


def test_a_pinned_dataset_ref_is_split_into_uri_and_manifest_digest() -> None:
    digest = "sha256:" + "d" * 64
    resolver = CompactSubmissionResolver(
        "local", {"gr00t": LeRobotRecipe.gr00t()}, FakeDatasetResolver(), DEFAULTS["local"]
    )

    resolved = resolver.resolve(request(dataset=f"local:boxes@{digest}"))

    assert resolved.dataset.uri == "local:boxes"
    assert resolved.dataset.manifest_digest == digest


def test_a_malformed_pinned_dataset_ref_is_refused() -> None:
    resolver = CompactSubmissionResolver(
        "local", {"gr00t": LeRobotRecipe.gr00t()}, FakeDatasetResolver(), DEFAULTS["local"]
    )

    with pytest.raises(PreflightError, match="invalid pinned ref"):
        resolver.resolve(request(dataset="local:boxes@sha256:abc"))


@pytest.mark.parametrize("backend", ["local", "aws_batch"])
def test_resolver_rejects_invalid_recipe_overrides_before_orchestration(backend: str) -> None:
    resolver = CompactSubmissionResolver(
        backend, {"gr00t": LeRobotRecipe.gr00t()}, FakeDatasetResolver(), DEFAULTS[backend]
    )

    with pytest.raises(InvalidJobSpec, match="greater than or equal to 1"):
        resolver.resolve(request(hyperparams={"steps": 0}))


def test_resolver_forwards_base_checkpoint_when_supplied() -> None:
    resolver = CompactSubmissionResolver(
        "aws_batch", {"gr00t": LeRobotRecipe.gr00t()}, FakeDatasetResolver(), DEFAULTS["aws_batch"]
    )

    resolved = resolver.resolve(request(base_checkpoint="s3:bucket/base-models/v1"))

    assert resolved.base_checkpoint is not None
    assert resolved.base_checkpoint.uri == "s3:bucket/base-models/v1"


def test_resolver_omits_base_checkpoint_when_not_supplied() -> None:
    resolver = CompactSubmissionResolver(
        "local", {"gr00t": LeRobotRecipe.gr00t()}, FakeDatasetResolver(), DEFAULTS["local"]
    )

    resolved = resolver.resolve(request())

    assert resolved.base_checkpoint is None


def test_resolver_forwards_runtime_timeout_and_resources() -> None:
    resolver = CompactSubmissionResolver(
        "aws_batch", {"gr00t": LeRobotRecipe.gr00t()}, FakeDatasetResolver(), DEFAULTS["aws_batch"]
    )

    resolved = resolver.resolve(
        request(runtime_timeout_seconds=3600, resources={"gpu_count": 4, "vcpu": 48, "memory_mib": 196608})
    )

    assert resolved.runtime_timeout_seconds == 3600
    assert resolved.resources.gpu_count == 4


def test_resolver_forwards_the_split_request_for_the_orchestrator_to_resolve() -> None:
    resolver = CompactSubmissionResolver(
        "local", {"gr00t": LeRobotRecipe.gr00t()}, FakeDatasetResolver(), DEFAULTS["local"]
    )

    resolved = resolver.resolve(request(split={"eval_fraction": 0.1, "test_fraction": 0.1, "seed": 3}))

    assert resolved.split is not None
    assert (resolved.split.eval_fraction, resolved.split.test_fraction, resolved.split.seed) == (0.1, 0.1, 3)


@pytest.mark.parametrize(
    ("backend", "expected"), [("local", "local:run-1"), ("aws_batch", "s3:bucket/published/run-1")]
)
def test_resolver_qualifies_a_bare_output_name_per_backend(backend: str, expected: str) -> None:
    resolver = CompactSubmissionResolver(
        backend, {"gr00t": LeRobotRecipe.gr00t()}, FakeDatasetResolver(), DEFAULTS[backend]
    )

    assert resolver.resolve(request(output="run-1")).output.uri == expected
    assert resolver.resolve(request(output="s3:other/published/x")).output.uri == "s3:other/published/x"


def test_resolver_defaults_the_image_and_rejects_a_backend_without_one() -> None:
    recipes = {"gr00t": LeRobotRecipe.gr00t()}
    local = CompactSubmissionResolver("local", recipes, FakeDatasetResolver(), DEFAULTS["local"])
    batch = CompactSubmissionResolver("aws_batch", recipes, FakeDatasetResolver(), DEFAULTS["aws_batch"])

    assert local.resolve(request(image_digest=None)).image_digest == "labs-lerobot-train:local"
    with pytest.raises(PreflightError, match="no default trainer image"):
        batch.resolve(request(image_digest=None))

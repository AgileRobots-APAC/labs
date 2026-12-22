from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest
from lerobot_fixture import CONTRACT
from pipeline_artifacts.dataset_structure import DatasetInventory, EpisodeMeta
from pipeline_artifacts.manifest import content_digest

from training.adapters.json_repository import JsonJobRepository
from training.adapters.presets import load_presets, read_preset
from training.application.compact_submission import BackendDefaults, CompactSubmissionResolver
from training.application.orchestrator import Orchestrator
from training.application.ports import ManifestedDataset
from training.application.preflight import Preflight
from training.application.submission import SubmissionPlanner
from training.domain.models import CompactSubmitJob, PolicyContractSnapshot
from training.recipes.registry import build_recipes

DEFAULTS = {
    "local": BackendDefaults(output_root="local:", image="labs-lerobot-train:local"),
    "aws_batch": BackendDefaults(
        output_root="s3:<checkpoint-bucket>/published/",
        image="<ecr-repository>@sha256:<digest>",
        base_checkpoints={
            "gr00t": "s3:<checkpoint-bucket>/base-models/gr00t",
            "pi05": "s3:<checkpoint-bucket>/base-models/pi05",
            "molmoact2": "s3:<checkpoint-bucket>/base-models/molmoact2",
        },
    ),
}
PRESETS = sorted((Path(__file__).parents[1] / "examples").glob("*.json"))


class FixedManifests:
    def __init__(self, policy_type: str) -> None:
        self._policy_type = policy_type

    def read(self, dataset_uri: str) -> ManifestedDataset:
        snapshot = PolicyContractSnapshot(content=CONTRACT, digest=content_digest(CONTRACT))
        return ManifestedDataset("sha256:" + "d" * 64, snapshot, "sha256:" + "e" * 64, self._policy_type)


class FixedDataset:
    def has_quantile_stats(self, dataset_uri: str) -> bool:
        return True

    def read(self, dataset_uri: str) -> DatasetInventory:
        return DatasetInventory(
            episodes=tuple(EpisodeMeta(index=index, task="pick", length=250) for index in range(200))
        )


class AcceptingBackend:
    def check_submittable(self, spec: object) -> None:
        pass


@pytest.mark.parametrize("smoke", [False, True], ids=["full", "smoke"])
@pytest.mark.parametrize("preset", PRESETS, ids=lambda path: path.name)
def test_every_preset_resolves_as_a_full_run_and_as_its_smoke(tmp_path, preset: Path, smoke: bool) -> None:
    loaded = read_preset(preset)
    request = CompactSubmitJob.model_validate(loaded.request.model_dump(exclude_unset=True) | {"smoke": smoke})
    backend = loaded.backend
    recipes = build_recipes()
    orchestrator = Orchestrator(
        JsonJobRepository(tmp_path),
        recipes,
        {backend: AcceptingBackend()},  # type: ignore[dict-item]
        Preflight(),
        "test",
        lambda: "job-preset",
        lambda: datetime(2026, 9, 24, tzinfo=UTC),
        planner=SubmissionPlanner(
            datasets=FixedDataset(),
            manifests=FixedManifests(request.recipe_id),
            smoke_output_roots={"local": "local:smoke", "s3": "s3:<checkpoint-bucket>/published/smoke"},
        ),
    )

    result = orchestrator.dry_run(
        CompactSubmissionResolver(backend, recipes, FixedDataset(), DEFAULTS[backend]).resolve(request)
    )

    assert result.spec.split is not None and result.spec.split.eval
    assert any(argument.startswith("--eval_steps=") for argument in result.rendered_argv)
    if smoke:
        assert result.spec.hyperparams.steps == result.spec.hyperparams.eval_steps == 100
        assert result.spec.output.uri.endswith(("local:smoke/job-preset", "/published/smoke/job-preset"))


def _local_template() -> dict[str, object]:
    return cast(dict[str, object], json.loads((PRESETS[0].parent / "pi05-local-1gpu-48gb.json").read_text()))


def test_preset_backend_and_gpu_memory_come_from_its_name(tmp_path) -> None:
    for name, gpus, extra in (
        ("pi05-local-1gpu-48gb", 1, {}),
        ("pi05-aws-8gpu-96gb", 8, {"recommended_instance": "g7e.48xlarge"}),
    ):
        request = _local_template() | {"resources": {"gpu_count": gpus}} | extra
        (tmp_path / f"{name}.json").write_text(json.dumps(request))

    assert [
        (preset.name, preset.backend, preset.gpu_memory_gb, preset.recommended_instance)
        for preset in load_presets(tmp_path)
    ] == [
        ("pi05-aws-8gpu-96gb", "aws_batch", 96, "g7e.48xlarge"),
        ("pi05-local-1gpu-48gb", "local", 48, None),
    ]


@pytest.mark.parametrize(
    ("name", "extra", "error"),
    [
        ("pi05-aws-1gpu-48gb", {}, r"pi05-aws-1gpu-48gb\.json must set recommended_instance"),
        ("pi05-local-1gpu-48gb", {"recommended_instance": "g6e.4xlarge"}, r"runs locally, so it cannot set"),
    ],
    ids=["aws-without", "local-with"],
)
def test_only_an_aws_preset_names_its_instance_and_it_must(
    tmp_path, name: str, extra: dict[str, str], error: str
) -> None:
    (tmp_path / f"{name}.json").write_text(json.dumps(_local_template() | extra))

    with pytest.raises(ValueError, match=error):
        load_presets(tmp_path)


@pytest.mark.parametrize("name", ["pi05", "pi05-gcp-8gpu-96gb", "pi05-local-1gpu"])
def test_a_misnamed_preset_fails_startup_naming_the_file(tmp_path, name: str) -> None:
    (tmp_path / f"{name}.json").write_text(json.dumps(_local_template()))

    with pytest.raises(ValueError, match=rf"{name}\.json.*<recipe>-<local\|aws>-<gpus>gpu-<memory>gb"):
        load_presets(tmp_path)


def test_a_preset_whose_name_disagrees_with_its_gpu_count_fails_startup(tmp_path) -> None:
    request = _local_template() | {"resources": {"gpu_count": 1}}
    (tmp_path / "pi05-local-2gpu-96gb.json").write_text(json.dumps(request))

    with pytest.raises(ValueError, match=r"pi05-local-2gpu-96gb\.json names 2 GPUs but requests 1"):
        load_presets(tmp_path)

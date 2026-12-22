from __future__ import annotations

import json
from dataclasses import dataclass

import pytest
from lerobot_fixture import HYPERPARAMS

from training.adapters.local_dataset import LocalDatasetStats
from training.adapters.local_models import EmbodimentTagCheck, LocalBaseCheckpointCheck
from training.application.errors import PreflightError
from training.application.preflight import (
    BackendCapabilityCheck,
    ContractCompatibilityCheck,
    Preflight,
)
from training.domain.models import CheckpointRef, Gr00tHyperParams, JobSpec, PolicyContractSnapshot, StoredDatasetRef
from training.recipes.lerobot import LeRobotRecipe


def make_spec(backend: str = "local") -> JobSpec:
    return JobSpec.model_validate(
        {
            "job_id": "job-01k4x4jj6f6n1w40e3y4gg7v9d",
            "recipe_id": "pi05",
            "backend": backend,
            "dataset": {"type": "stored", "uri": "local:test-dataset", "manifest_digest": "sha256:" + "d" * 64},
            "policy_interface_digest": "sha256:" + "e" * 64,
            "output": {"uri": "local:output"},
            "hyperparams": HYPERPARAMS,
            "contract": {
                "content": {},
                "digest": "sha256:44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
            },
            "image_digest": "sha256:image",
            "trainer_version": "lerobot==0.7.0",
        }
    )


def test_backend_capability_check_names_expected_and_actual_backend() -> None:
    with pytest.raises(PreflightError, match=r"recipe pi05 supports \['aws_batch', 'local'\], got slurm"):
        BackendCapabilityCheck().validate(make_spec("slurm"), LeRobotRecipe.pi05())


def test_preflight_keeps_deterministic_and_environmental_checks_in_separate_ordered_halves() -> None:
    calls: list[str] = []

    @dataclass(frozen=True)
    class RecordingCheck:
        name: str

        def validate(self, spec, recipe) -> None:
            calls.append(self.name)

    preflight = Preflight(
        deterministic_checks=(RecordingCheck("deterministic-1"), RecordingCheck("deterministic-2")),
        environmental_checks=(RecordingCheck("environmental"),),
    )

    preflight.run_deterministic(make_spec(), LeRobotRecipe.pi05())
    assert calls == ["deterministic-1", "deterministic-2"]

    preflight.run_environmental(make_spec(), LeRobotRecipe.pi05())
    assert calls == ["deterministic-1", "deterministic-2", "environmental"]


def test_contract_check_rejects_content_whose_digest_is_not_canonical() -> None:
    spec = make_spec().model_copy(
        update={"contract": PolicyContractSnapshot(content={"state": ["arm"]}, digest="sha256:not-the-content")}
    )

    with pytest.raises(PreflightError, match="frozen dataset contract digest"):
        ContractCompatibilityCheck().validate(spec, LeRobotRecipe.pi05())


def test_contract_check_names_recipe_mismatch_and_honors_recorded_override() -> None:
    @dataclass(frozen=True)
    class ContractRecipe:
        recipe_id: str = "pi05"
        supported_backends: frozenset[str] = frozenset({"local"})
        expected_contract_digest: str = "sha256:expected"
        stock_base_checkpoint = None
        stock_base_source = None

        def render(self, spec: JobSpec) -> list[str]:
            return []

    spec = make_spec()
    with pytest.raises(PreflightError, match="recipe pi05 expects contract sha256:expected"):
        ContractCompatibilityCheck().validate(spec, ContractRecipe())

    ContractCompatibilityCheck().validate(spec.model_copy(update={"allow_contract_mismatch": True}), ContractRecipe())


def test_local_dataset_stats_detects_genuine_quantile_stats(tmp_path) -> None:
    dataset = tmp_path / "test-dataset" / "meta"
    dataset.mkdir(parents=True)
    dataset.joinpath("stats.json").write_text(
        json.dumps(
            {
                "observation.state": {"q01": [-1.0, -2.0], "q99": [1.0, 2.0]},
                "action": {"q01": [-0.5], "q99": [0.5]},
            }
        )
    )

    assert LocalDatasetStats(tmp_path).has_quantile_stats("local:test-dataset") is True


def test_local_dataset_stats_rejects_placeholder_quantile_stats(tmp_path) -> None:
    dataset = tmp_path / "test-dataset" / "meta"
    dataset.mkdir(parents=True)
    dataset.joinpath("stats.json").write_text(
        json.dumps(
            {
                "observation.state": {"q01": [0.0, 0.0], "q99": [0.0, 0.0]},
                "action": {"q01": [0.0], "q99": [0.0]},
            }
        )
    )

    assert LocalDatasetStats(tmp_path).has_quantile_stats("local:test-dataset") is False


def test_local_dataset_stats_treats_missing_stats_file_as_no_quantile_stats(tmp_path) -> None:
    (tmp_path / "test-dataset" / "meta").mkdir(parents=True)

    assert LocalDatasetStats(tmp_path).has_quantile_stats("local:test-dataset") is False


def test_local_base_checkpoint_check_names_stock_model_fetch_command(tmp_path) -> None:
    recipe = LeRobotRecipe.gr00t()
    spec = make_spec("local").model_copy(
        update={
            "recipe_id": "gr00t",
            "base_checkpoint": recipe.stock_base_checkpoint,
            "hyperparams": Gr00tHyperParams(steps=10, batch_size=1, learning_rate=0.0001, save_freq=5, log_freq=5),
        }
    )
    check = LocalBaseCheckpointCheck(tmp_path)

    with pytest.raises(PreflightError, match="labs-train models fetch gr00t"):
        check.validate(spec, recipe)

    target = tmp_path / "gr00t" / "base-models" / "gr00t-n1.7-3b"
    target.mkdir(parents=True)
    (target / ".stage_complete").touch()
    (target / ".artifact-source.json").write_text(
        json.dumps(recipe.stock_base_source.model_dump()) if recipe.stock_base_source is not None else ""
    )
    check.validate(spec, recipe)


def test_local_base_checkpoint_check_rejects_stale_stock_provenance(tmp_path) -> None:
    recipe = LeRobotRecipe.gr00t()
    spec = make_spec("local").model_copy(
        update={
            "recipe_id": "gr00t",
            "base_checkpoint": recipe.stock_base_checkpoint,
            "hyperparams": Gr00tHyperParams(steps=10, batch_size=1, learning_rate=0.0001, save_freq=5, log_freq=5),
        }
    )
    target = tmp_path / "gr00t" / "base-models" / "gr00t-n1.7-3b"
    target.mkdir(parents=True)
    (target / ".stage_complete").touch()
    (target / ".artifact-source.json").write_text(json.dumps({"repo_id": "nvidia/GR00T-N1.7-3B", "revision": "0" * 40}))

    with pytest.raises(PreflightError, match="labs-train models fetch gr00t"):
        LocalBaseCheckpointCheck(tmp_path).validate(spec, recipe)


def test_embodiment_tag_check_passes_when_checkpoint_ships_no_mapping_file(tmp_path) -> None:
    recipe = LeRobotRecipe.gr00t()
    spec = make_spec("local").model_copy(
        update={
            "recipe_id": "gr00t",
            "base_checkpoint": recipe.stock_base_checkpoint,
            "hyperparams": Gr00tHyperParams(steps=10, batch_size=1, learning_rate=0.0001, save_freq=5, log_freq=5),
        }
    )

    EmbodimentTagCheck(tmp_path).validate(spec, recipe)


def test_embodiment_tag_check_fails_when_mapping_omits_new_embodiment(tmp_path) -> None:
    recipe = LeRobotRecipe.gr00t()
    spec = make_spec("local").model_copy(
        update={
            "recipe_id": "gr00t",
            "base_checkpoint": recipe.stock_base_checkpoint,
            "hyperparams": Gr00tHyperParams(steps=10, batch_size=1, learning_rate=0.0001, save_freq=5, log_freq=5),
        }
    )
    target = tmp_path / "gr00t" / "base-models" / "gr00t-n1.7-3b"
    target.mkdir(parents=True)
    target.joinpath("embodiment_id.json").write_text(json.dumps({"simpler_env_google": 0}))

    with pytest.raises(PreflightError, match="new_embodiment"):
        EmbodimentTagCheck(tmp_path).validate(spec, recipe)


def test_embodiment_tag_check_passes_when_mapping_includes_new_embodiment(tmp_path) -> None:
    recipe = LeRobotRecipe.gr00t()
    spec = make_spec("local").model_copy(
        update={
            "recipe_id": "gr00t",
            "base_checkpoint": recipe.stock_base_checkpoint,
            "hyperparams": Gr00tHyperParams(steps=10, batch_size=1, learning_rate=0.0001, save_freq=5, log_freq=5),
        }
    )
    target = tmp_path / "gr00t" / "base-models" / "gr00t-n1.7-3b"
    target.mkdir(parents=True)
    target.joinpath("embodiment_id.json").write_text(json.dumps({"simpler_env_google": 0, "new_embodiment": 10}))

    EmbodimentTagCheck(tmp_path).validate(spec, recipe)


def test_embodiment_tag_check_ignores_non_gr00t_recipes(tmp_path) -> None:
    EmbodimentTagCheck(tmp_path).validate(make_spec("local"), LeRobotRecipe.pi05())


def test_local_filesystem_checks_defer_s3_refs_to_materializer(tmp_path) -> None:
    recipe = LeRobotRecipe.gr00t()
    spec = make_spec("local").model_copy(
        update={
            "recipe_id": "gr00t",
            "dataset": StoredDatasetRef(uri="s3:bucket/dataset", manifest_digest="sha256:" + "d" * 64),
            "base_checkpoint": CheckpointRef(uri="s3:bucket/base"),
            "hyperparams": Gr00tHyperParams(steps=10, batch_size=1, learning_rate=0.0001, save_freq=5, log_freq=5),
        }
    )
    validated = JobSpec.model_validate(spec.model_dump())

    LocalBaseCheckpointCheck(tmp_path).validate(validated, recipe)

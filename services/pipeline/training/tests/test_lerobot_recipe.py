from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from training.domain.models import (
    STORED_RECORD_CONTEXT,
    JobSpec,
    LeRobotCommonHyperParams,
    MolmoAct2HyperParams,
    Pi05HyperParams,
)
from training.recipes.lerobot import LEROBOT_TRAINER_VERSION, LeRobotRecipe


def make_spec(
    recipe_id: str,
    hyperparams: dict[str, object],
    *,
    dataset_quantile_stats: bool = False,
    tracking: dict[str, object] | None = None,
    **fields: object,
) -> JobSpec:
    return JobSpec.model_validate(
        fields
        | {
            "tracking": tracking,
            "job_id": "job-01k4x4jj6f6n1w40e3y4gg7v9d",
            "recipe_id": recipe_id,
            "backend": "local",
            "dataset": {"type": "stored", "uri": "local:test-dataset", "manifest_digest": "sha256:" + "d" * 64},
            "policy_interface_digest": "sha256:" + "e" * 64,
            "dataset_quantile_stats": dataset_quantile_stats,
            "output": {"uri": f"local:{recipe_id}-output"},
            "hyperparams": {"policy": recipe_id} | hyperparams,
            "contract": {
                "content": {},
                "digest": "sha256:44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
            },
            "image_digest": f"sha256:{recipe_id}",
            "trainer_version": "lerobot==0.7.0",
        }
    )


def test_gr00t_recipe_renders_native_lerobot_argv_with_explicit_base_model() -> None:
    spec = make_spec(
        "gr00t",
        {"steps": 20000, "batch_size": 16, "learning_rate": 0.0001, "save_freq": 5000, "num_workers": 8},
    )

    argv = LeRobotRecipe.gr00t().render(spec)

    assert argv[:-1] == [
        "lerobot-train",
        "--policy.type=groot",
        "--policy.base_model_path=/workspace/base_model",
        "--policy.push_to_hub=false",
        "--policy.chunk_size=16",
        "--policy.n_action_steps=16",
        "--dataset.repo_id=/workspace/dataset",
        "--output_dir=/workspace/output",
        "--steps=20000",
        "--batch_size=16",
        "--policy.optimizer_lr=0.0001",
        "--save_freq=5000",
        "--num_workers=8",
        "--log_freq=200",
        "--seed=1000",
        "--policy.tune_top_llm_layers=4",
        "--policy.dtype=float32",
        "--policy.max_steps=20000",
        "--dataset.image_transforms.enable=true",
    ]
    transforms = json.loads(argv[-1].removeprefix("--dataset.image_transforms.tfs="))
    assert set(transforms) == {"brightness", "contrast", "saturation", "hue"}


def test_gr00t_recipe_tunes_top_llm_layers_and_warmup_and_augmentation_for_n16_parity() -> None:
    spec = make_spec(
        "gr00t",
        {"steps": 30000, "batch_size": 16, "learning_rate": 0.0001, "save_freq": 5000, "tune_top_llm_layers": 6},
    )

    argv = LeRobotRecipe.gr00t().render(spec)

    assert "--policy.tune_top_llm_layers=6" in argv
    assert "--policy.max_steps=30000" in argv
    assert "--dataset.image_transforms.enable=true" in argv
    transforms_arg = next(arg for arg in argv if arg.startswith("--dataset.image_transforms.tfs="))
    transforms = json.loads(transforms_arg.removeprefix("--dataset.image_transforms.tfs="))
    assert "affine" not in transforms
    assert "sharpness" not in transforms
    assert transforms["brightness"]["kwargs"]["brightness"] == [0.7, 1.3]
    assert transforms["contrast"]["kwargs"]["contrast"] == [0.6, 1.4]
    assert transforms["saturation"]["kwargs"]["saturation"] == [0.5, 1.5]
    assert transforms["hue"]["kwargs"]["hue"] == [-0.08, 0.08]


def test_pi05_recipe_does_not_render_gr00t_only_flags() -> None:
    spec = make_spec(
        "pi05",
        {"steps": 50000, "batch_size": 4, "learning_rate": 0.000025, "save_freq": 20000, "num_workers": 4},
    )

    argv = LeRobotRecipe.pi05().render(spec)

    assert not any("tune_top_llm_layers" in arg for arg in argv)
    assert not any("max_steps" in arg for arg in argv)
    assert not any("image_transforms" in arg for arg in argv)


@pytest.mark.parametrize("recipe", [LeRobotRecipe.gr00t(), LeRobotRecipe.pi05(), LeRobotRecipe.molmoact2()])
def test_every_recipe_sets_the_learning_rate_on_the_policy_preset_lerobot_builds_its_optimizer_from(
    recipe: LeRobotRecipe,
) -> None:
    hyperparams = recipe.default_hyperparams | {"learning_rate": 0.0003}

    argv = recipe.render(make_spec(recipe.recipe_id, hyperparams))

    assert "--policy.optimizer_lr=0.0003" in argv
    assert not any(arg.startswith("--optimizer.lr") for arg in argv)


@pytest.mark.parametrize(("model", "floor"), [(Pi05HyperParams, 2.5e-6), (MolmoAct2HyperParams, 1e-6)])
def test_a_cosine_preset_refuses_a_learning_rate_at_or_below_its_decay_floor(model: type, floor: float) -> None:
    base = {"steps": 100, "batch_size": 1, "save_freq": 100, "log_freq": 10}

    with pytest.raises(ValidationError, match="must exceed the schedule's decay floor"):
        model.model_validate(base | {"learning_rate": floor})
    assert model.model_validate(base | {"learning_rate": floor * 2}).learning_rate == floor * 2
    assert model.model_validate(base | {"learning_rate": floor}, context=STORED_RECORD_CONTEXT)


def test_a_policy_hyperparameter_model_must_declare_its_decay_floor() -> None:
    with pytest.raises(TypeError, match="must declare scheduler_decay_lr"):

        class _Undeclared(LeRobotCommonHyperParams):
            pass


def test_pi05_recipe_uses_same_container_contract_without_gr00t_base_flag() -> None:
    spec = make_spec(
        "pi05",
        {"steps": 50000, "batch_size": 4, "learning_rate": 0.000025, "save_freq": 20000, "num_workers": 4},
    )

    argv = LeRobotRecipe.pi05().render(spec)

    assert argv[:8] == [
        "lerobot-train",
        "--policy.type=pi05",
        "--policy.pretrained_path=/workspace/base_model",
        "--policy.push_to_hub=false",
        "--policy.chunk_size=16",
        "--policy.n_action_steps=16",
        "--dataset.repo_id=/workspace/dataset",
        "--output_dir=/workspace/output",
    ]
    assert "--policy.base_model_path=/workspace/base_model" not in argv


def test_pi05_recipe_falls_back_to_mean_std_normalization() -> None:
    spec = make_spec(
        "pi05",
        {"steps": 50000, "batch_size": 4, "learning_rate": 0.000025, "save_freq": 20000, "num_workers": 4},
    )

    argv = LeRobotRecipe.pi05().render(spec)

    norm_arg = next(arg for arg in argv if arg.startswith("--policy.normalization_mapping="))
    normalization_mapping = json.loads(norm_arg.removeprefix("--policy.normalization_mapping="))
    assert normalization_mapping == {"VISUAL": "IDENTITY", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"}


def test_pi05_recipe_uses_quantile_normalization_when_dataset_has_genuine_stats() -> None:
    spec = make_spec(
        "pi05",
        {"steps": 50000, "batch_size": 4, "learning_rate": 0.000025, "save_freq": 20000, "num_workers": 4},
        dataset_quantile_stats=True,
    )

    argv = LeRobotRecipe.pi05().render(spec)

    norm_arg = next(arg for arg in argv if arg.startswith("--policy.normalization_mapping="))
    normalization_mapping = json.loads(norm_arg.removeprefix("--policy.normalization_mapping="))
    assert normalization_mapping == {"VISUAL": "IDENTITY", "STATE": "QUANTILES", "ACTION": "QUANTILES"}


def test_pi05_recipe_pins_dtype_and_freeze_vision_encoder() -> None:
    spec = make_spec(
        "pi05",
        {
            "steps": 50000,
            "batch_size": 4,
            "learning_rate": 0.000025,
            "save_freq": 20000,
            "num_workers": 4,
            "dtype": "bfloat16",
            "freeze_vision_encoder": True,
        },
    )

    argv = LeRobotRecipe.pi05().render(spec)

    assert "--policy.dtype=bfloat16" in argv
    assert "--policy.freeze_vision_encoder=true" in argv


def test_pi05_recipe_pins_gradient_checkpointing_and_train_expert_only() -> None:
    spec = make_spec(
        "pi05",
        {
            "steps": 50000,
            "batch_size": 4,
            "learning_rate": 0.000025,
            "save_freq": 20000,
            "num_workers": 4,
            "gradient_checkpointing": True,
            "train_expert_only": True,
        },
    )

    argv = LeRobotRecipe.pi05().render(spec)

    assert "--policy.gradient_checkpointing=true" in argv
    assert "--policy.train_expert_only=true" in argv


def test_seed_is_rendered_as_top_level_flag_for_both_recipes() -> None:
    pi05_spec = make_spec(
        "pi05",
        {"steps": 50000, "batch_size": 4, "learning_rate": 0.000025, "save_freq": 20000, "seed": 7},
    )
    gr00t_spec = make_spec(
        "gr00t",
        {"steps": 20000, "batch_size": 16, "learning_rate": 0.0001, "save_freq": 5000, "seed": 7},
    )

    assert "--seed=7" in LeRobotRecipe.pi05().render(pi05_spec)
    assert "--seed=7" in LeRobotRecipe.gr00t().render(gr00t_spec)
    assert not any(arg == "--policy.seed=7" for arg in LeRobotRecipe.pi05().render(pi05_spec))


def test_gr00t_recipe_pins_dtype_and_never_the_deprecated_model_params_fp32() -> None:
    base = {"steps": 100, "batch_size": 1, "learning_rate": 0.0001, "save_freq": 100, "log_freq": 10}

    low = LeRobotRecipe.gr00t().render(make_spec("gr00t", base | {"dtype": "bfloat16"}))

    assert "--policy.dtype=bfloat16" in low
    assert not any("model_params_fp32" in arg for arg in low)
    with pytest.raises(ValidationError, match="model_params_fp32"):
        make_spec("gr00t", base | {"model_params_fp32": False})


def test_gr00t_recipe_never_receives_pi05_only_flags() -> None:
    spec = make_spec(
        "gr00t",
        {"steps": 20000, "batch_size": 16, "learning_rate": 0.0001, "save_freq": 5000, "num_workers": 8},
    )

    argv = LeRobotRecipe.gr00t().render(spec)

    assert not any(
        "freeze_vision_encoder" in arg or "gradient_checkpointing" in arg or "train_expert_only" in arg for arg in argv
    )


def test_hyperparameters_refuse_another_familys_fields() -> None:
    base = {"steps": 100, "batch_size": 1, "learning_rate": 0.0001, "save_freq": 100, "log_freq": 10}

    with pytest.raises(ValidationError, match="freeze_vision_encoder"):
        make_spec("gr00t", base | {"freeze_vision_encoder": True})
    with pytest.raises(ValidationError, match="tune_top_llm_layers"):
        make_spec("pi05", base | {"tune_top_llm_layers": 4})
    with pytest.raises(ValidationError, match="freeze_vision_encoder"):
        make_spec("molmoact2", base | {"freeze_vision_encoder": True})
    with pytest.raises(ValidationError, match="train_mode_vlm"):
        make_spec("pi05", base | {"train_mode_vlm": "lora"})


def test_a_recipe_refuses_to_render_another_familys_hyperparameters() -> None:
    base = {"policy": "pi05", "steps": 100, "batch_size": 1, "learning_rate": 0.0001, "save_freq": 100, "log_freq": 10}

    with pytest.raises(ValueError, match="recipe gr00t cannot render pi05 hyperparameters"):
        LeRobotRecipe.gr00t().render(make_spec("gr00t", base))
    with pytest.raises(ValueError, match="recipe molmoact2 cannot render pi05 hyperparameters"):
        LeRobotRecipe.molmoact2().render(make_spec("molmoact2", base))


MOLMOACT2 = {"steps": 20000, "batch_size": 4, "learning_rate": 0.00001, "save_freq": 5000}


def test_molmoact2_recipe_trains_from_the_original_weights_with_the_learning_rate_on_the_policy() -> None:
    argv = LeRobotRecipe.molmoact2().render(make_spec("molmoact2", MOLMOACT2))

    assert argv[:3] == ["lerobot-train", "--policy.type=molmoact2", "--policy.checkpoint_path=/workspace/base_model"]
    assert "--policy.optimizer_lr=1e-05" in argv
    assert not any(arg.startswith(("--optimizer.lr", "--policy.path", "--policy.pretrained_path")) for arg in argv)


def test_molmoact2_recipe_renders_its_hyperparameters_and_pins_the_continuous_flow_head() -> None:
    hyperparams = MOLMOACT2 | {
        "train_mode_vlm": "fft",
        "setup_type": "single franka fr3 arm",
        "control_mode": "delta joint pose",
        "dtype": "float32",
        "gradient_checkpointing": False,
    }

    argv = LeRobotRecipe.molmoact2().render(make_spec("molmoact2", hyperparams))

    assert {
        "--policy.train_mode_vlm=fft",
        "--policy.setup_type=single franka fr3 arm",
        "--policy.control_mode=delta joint pose",
        "--policy.dtype=float32",
        "--policy.gradient_checkpointing=false",
        "--policy.action_mode=continuous",
        "--policy.num_flow_timesteps=8",
        "--policy.freeze_embedding=true",
        "--policy.normalize_gripper=false",
        "--policy.enable_knowledge_insulation=false",
    } <= set(argv)


def test_molmoact2_recipe_decays_its_learning_rate_over_the_run_not_upstreams_fixed_24k_steps() -> None:
    argv = LeRobotRecipe.molmoact2().render(make_spec("molmoact2", MOLMOACT2 | {"steps": 30000}))

    assert "--policy.scheduler_decay_steps=30000" in argv


@pytest.mark.parametrize(
    ("quantile_stats", "statistic"), [(False, "MEAN_STD"), (True, "QUANTILES")], ids=["mean-std", "quantiles"]
)
def test_molmoact2_recipe_normalizes_like_pi05(quantile_stats: bool, statistic: str) -> None:
    spec = make_spec("molmoact2", MOLMOACT2, dataset_quantile_stats=quantile_stats)

    argv = LeRobotRecipe.molmoact2().render(spec)

    norm_arg = next(arg for arg in argv if arg.startswith("--policy.normalization_mapping="))
    assert json.loads(norm_arg.removeprefix("--policy.normalization_mapping=")) == {
        "VISUAL": "IDENTITY",
        "STATE": statistic,
        "ACTION": statistic,
    }


def test_molmoact2_recipe_never_receives_gr00t_or_pi05_only_flags() -> None:
    argv = LeRobotRecipe.molmoact2().render(make_spec("molmoact2", MOLMOACT2))

    assert not any(
        flag in arg
        for arg in argv
        for flag in (
            "tune_top_llm_layers",
            "max_steps",
            "image_transforms",
            "freeze_vision_encoder",
            "train_expert_only",
        )
    )


def test_molmoact2_hyperparameters_default_to_its_30_step_horizon_in_bfloat16() -> None:
    hyperparams = make_spec("molmoact2", MOLMOACT2).hyperparams

    assert (hyperparams.chunk_size, hyperparams.n_action_steps, hyperparams.dtype) == (30, 30, "bfloat16")


def test_molmoact2_hyperparameters_bound_their_prompt_and_vlm_mode() -> None:
    with pytest.raises(ValidationError, match="train_mode_vlm"):
        make_spec("molmoact2", MOLMOACT2 | {"train_mode_vlm": "full"})
    with pytest.raises(ValidationError, match="setup_type"):
        make_spec("molmoact2", MOLMOACT2 | {"setup_type": ""})
    with pytest.raises(ValidationError, match="control_mode"):
        make_spec("molmoact2", MOLMOACT2 | {"control_mode": ""})


def test_action_chunking_hyperparameters_override_recipe_defaults() -> None:
    spec = make_spec(
        "gr00t",
        {
            "steps": 10,
            "batch_size": 1,
            "learning_rate": 0.0001,
            "save_freq": 5,
            "log_freq": 5,
            "chunk_size": 40,
            "n_action_steps": 32,
        },
    )

    argv = LeRobotRecipe.gr00t().render(spec)

    assert "--policy.chunk_size=40" in argv
    assert "--policy.n_action_steps=32" in argv


def test_lerobot_recipes_declare_immutable_stock_base_refs() -> None:
    gr00t = LeRobotRecipe.gr00t()
    pi05 = LeRobotRecipe.pi05()

    assert gr00t.supported_backends == frozenset({"local", "aws_batch"})
    assert pi05.supported_backends == frozenset({"local", "aws_batch"})
    assert gr00t.stock_base_checkpoint.uri == "local:base-models/gr00t-n1.7-3b"
    assert gr00t.stock_base_source.repo_id == "nvidia/GR00T-N1.7-3B"
    assert gr00t.stock_base_source.revision == "2fc962b973bccdd5d8ce4f67cc63b264d6886495"
    assert pi05.stock_base_checkpoint.uri == "local:base-models/pi05-base"
    assert pi05.stock_base_source.repo_id == "lerobot/pi05_base"
    assert pi05.stock_base_source.revision == "b211f3d44c36b6acfcf7ae94a64e8e96f75a64ba"


def test_molmoact2_trains_in_the_shared_trainer_image_on_every_backend_from_the_base_the_sidecar_reads() -> None:
    molmoact2 = LeRobotRecipe.molmoact2()

    assert molmoact2.supported_backends == frozenset({"local", "aws_batch"})
    assert molmoact2.trainer_version == LEROBOT_TRAINER_VERSION
    # the sidecar's molmoact2 loader looks for the base staged here, else this pinned revision
    assert molmoact2.stock_base_checkpoint.uri == "local:base-models/molmoact2-base"
    assert molmoact2.stock_base_source.repo_id == "allenai/MolmoAct2"
    assert molmoact2.stock_base_source.revision == "e432d85f6e039edca44afb93c262f3084ab72a9c"


def test_lerobot_hyperparameters_reject_unknown_or_unbounded_values() -> None:
    with pytest.raises(ValidationError):
        make_spec("gr00t", {"steps": 0, "batch_size": 16, "learning_rate": 0.0001, "save_freq": 5000})
    with pytest.raises(ValidationError):
        make_spec(
            "gr00t",
            {"steps": 10, "batch_size": 1, "learning_rate": 0.0001, "save_freq": 5, "global_batch_size": 8},
        )
    with pytest.raises(ValidationError):
        make_spec(
            "gr00t",
            {
                "steps": 10,
                "batch_size": 1,
                "learning_rate": 0.0001,
                "save_freq": 5,
                "chunk_size": 16,
                "n_action_steps": 32,
            },
        )


def test_lerobot_hyperparameters_reject_log_freq_and_save_freq_misaligned_with_steps() -> None:
    with pytest.raises(ValidationError):
        # log_freq (default 200) exceeds steps: TrainerProgress would never see a metrics line
        make_spec("gr00t", {"steps": 10, "batch_size": 1, "learning_rate": 0.0001, "save_freq": 5})
    with pytest.raises(ValidationError):
        # save_freq not a multiple of log_freq: step recovery drifts between checkpoints
        make_spec(
            "gr00t",
            {"steps": 100, "batch_size": 1, "learning_rate": 0.0001, "save_freq": 50, "log_freq": 30},
        )
    with pytest.raises(ValidationError):
        # save_freq exceeds steps: the run ends before a single checkpoint is produced
        make_spec(
            "gr00t",
            {"steps": 10, "batch_size": 1, "learning_rate": 0.0001, "save_freq": 20, "log_freq": 5},
        )


TRACKED = {"steps": 10, "batch_size": 1, "learning_rate": 0.0001, "save_freq": 5, "log_freq": 5}
JOB_ID = "job-01k4x4jj6f6n1w40e3y4gg7v9d"
RUN = {"project": "test-project", "run_name": f"gr00t-{JOB_ID}"}


def test_recipe_renders_no_tracking_flags_when_tracking_is_unset() -> None:
    argv = LeRobotRecipe.gr00t().render(make_spec("gr00t", TRACKED))

    assert not any(arg.startswith(("--trackio.", "--wandb.", "--job_name=")) for arg in argv)


def test_tracking_logs_the_specs_run_to_the_local_trackio_store() -> None:
    spec = make_spec("gr00t", TRACKED, tracking={"project": "test-project", "run_name": f"parity-{JOB_ID}"})

    argv = LeRobotRecipe.gr00t().render(spec)

    assert argv[-5:] == [
        "--trackio.enable=true",
        "--trackio.project=test-project",
        f"--trackio.run_name=parity-{JOB_ID}",
        "--trackio.disable_artifact=true",
        "--trackio.capture_console=false",
    ]


def test_tracking_leaves_resume_to_lerobot_so_only_a_checkpoint_resume_reattaches_the_run() -> None:
    argv = LeRobotRecipe.gr00t().render(make_spec("gr00t", TRACKED, tracking=RUN))

    assert not any(arg.startswith("--trackio.resume") for arg in argv)


@pytest.mark.parametrize("legacy", [{"mode": "offline"}, {"entity": "test-entity"}])
def test_tracking_refuses_the_removed_wandb_fields(legacy: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        make_spec("gr00t", TRACKED, tracking=RUN | legacy)


SPLIT = {"eval_fraction": 0.2, "test_fraction": 0.1, "seed": 3, "train": [0, 2, 3], "eval": [4], "test": [1]}
EVAL_HYPERPARAMS = {
    "steps": 1000,
    "batch_size": 1,
    "learning_rate": 0.0001,
    "save_freq": 500,
    "log_freq": 100,
    "eval_steps": 200,
    "max_eval_samples": 512,
}


def test_split_renders_the_listed_episodes_and_lerobot_eval_flags() -> None:
    spec = make_spec("gr00t", EVAL_HYPERPARAMS, split=SPLIT, episodes=[0, 2, 3, 4])

    argv = LeRobotRecipe.gr00t().render(spec)

    assert "--dataset.episodes=[0,2,3,4]" in argv
    assert "--dataset.eval_split=0.2" in argv
    assert [a for a in argv if a.startswith(("--eval", "--max_eval"))] == ["--eval_steps=200", "--max_eval_samples=512"]
    assert "--persistent_workers=false" in argv


def test_no_split_renders_no_eval_flags() -> None:
    argv = LeRobotRecipe.pi05().render(make_spec("pi05", EVAL_HYPERPARAMS | {"eval_steps": 0}))

    assert not [
        a
        for a in argv
        if a.startswith(("--dataset.eval_split", "--eval_steps", "--max_eval_samples", "--persistent_workers"))
    ]


def test_eval_steps_must_be_a_multiple_of_log_freq() -> None:
    with pytest.raises(ValidationError, match="eval_steps 150 is not a multiple of log_freq 100"):
        make_spec("gr00t", EVAL_HYPERPARAMS | {"eval_steps": 150})


def test_eval_steps_require_a_split_with_eval_episodes() -> None:
    with pytest.raises(ValidationError, match="eval_steps 200 needs a split with eval episodes"):
        make_spec("gr00t", EVAL_HYPERPARAMS)

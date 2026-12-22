from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, assert_never

from training.domain.models import (
    CheckpointRef,
    Gr00tHyperParams,
    HubModelSource,
    JobSpec,
    JobTracking,
    LeRobotCommonHyperParams,
    MolmoAct2HyperParams,
    Pi05HyperParams,
)

# N1.6 parity, not lerobot's own stock ranges: Isaac-GR00T's base checkpoint applies ColorJitter with
# single-float params {brightness: 0.3, contrast: 0.4, saturation: 0.5, hue: 0.08} (processor_config.json),
# equivalent to the [1-x, 1+x] ranges below. lerobot's own ImageTransformsConfig.tfs defaults (milder, plus
# a sharpness jitter N1.6 doesn't have) are noted per entry. A CLI override replaces the whole tfs dict
# rather than merging per-key, so every kept transform must be respecified in full.
_GR00T_IMAGE_TRANSFORMS: dict[str, dict[str, Any]] = {
    # lerobot default: brightness=[0.8, 1.2]
    "brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.7, 1.3]}},
    # lerobot default: contrast=[0.8, 1.2]
    "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.6, 1.4]}},
    # lerobot default: saturation=[0.5, 1.5] (already matches N1.6)
    "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.5, 1.5]}},
    # lerobot default: hue=[-0.05, 0.05]
    "hue": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"hue": [-0.08, 0.08]}},
}

# The lerobot the sidecar lock pins for the trainer image, recorded in every checkpoint manifest
LEROBOT_TRAINER_VERSION = "lerobot==0.7.0"

# CLI override replaces the whole dict (same draccus behavior as image_transforms above), so VISUAL
# must be respecified even though it matches pi05's own default
_QUANTILE_NORMALIZATION: dict[str, str] = {
    "VISUAL": "IDENTITY",
    "STATE": "QUANTILES",
    "ACTION": "QUANTILES",
}
_MEAN_STD_NORMALIZATION: dict[str, str] = {
    "VISUAL": "IDENTITY",
    "STATE": "MEAN_STD",
    "ACTION": "MEAN_STD",
}


@dataclass(frozen=True)
class LeRobotRecipe:
    recipe_id: str
    policy_type: str
    base_model_argument: str
    stock_base_checkpoint: CheckpointRef
    stock_base_source: HubModelSource
    default_hyperparams: dict[str, Any]
    hyperparameter_model: type[LeRobotCommonHyperParams]
    supported_backends: frozenset[str] = frozenset({"local", "aws_batch"})
    expected_contract_digest: str | None = None
    # One checkpoint at the end keeps a smoke to a single 25 GB GR00T save while still exercising publication
    smoke_hyperparams: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({"steps": 100, "save_freq": 100, "log_freq": 10})
    )
    smoke_episodes_per_task: int = 2
    required_codebase_version: str = "v3.0"
    trainer_version: str = LEROBOT_TRAINER_VERSION

    @classmethod
    def gr00t(cls) -> LeRobotRecipe:
        return cls(
            recipe_id="gr00t",
            policy_type="groot",
            base_model_argument="--policy.base_model_path",
            stock_base_checkpoint=CheckpointRef(uri="local:base-models/gr00t-n1.7-3b"),
            stock_base_source=HubModelSource(
                repo_id="nvidia/GR00T-N1.7-3B",
                revision="2fc962b973bccdd5d8ce4f67cc63b264d6886495",
            ),
            default_hyperparams={
                "policy": "gr00t",
                "steps": 20000,
                "batch_size": 16,
                "learning_rate": 0.0001,
                "save_freq": 5000,
                "num_workers": 4,
                # N1.6 parity: unfreeze the top 4 VLM decoder layers instead of leaving the backbone frozen
                "tune_top_llm_layers": 4,
                "dtype": "float32",
                # For gr00t n_action_steps needs to be equal to chunk_size: predict_action_chunk truncates to
                # min(..., chunk_size, n_action_steps) and action_buffer requires exactly chunk_size steps
                "chunk_size": 16,
                "n_action_steps": 16,
                "log_freq": 200,
                "seed": 1000,
                "eval_steps": 0,
                "max_eval_samples": 0,
            },
            hyperparameter_model=Gr00tHyperParams,
        )

    @classmethod
    def pi05(cls) -> LeRobotRecipe:
        return cls(
            recipe_id="pi05",
            policy_type="pi05",
            base_model_argument="--policy.pretrained_path",
            stock_base_checkpoint=CheckpointRef(uri="local:base-models/pi05-base"),
            stock_base_source=HubModelSource(
                repo_id="lerobot/pi05_base",
                revision="b211f3d44c36b6acfcf7ae94a64e8e96f75a64ba",
            ),
            default_hyperparams={
                "policy": "pi05",
                "steps": 30000,
                "batch_size": 16,
                "learning_rate": 0.000025,
                "save_freq": 5000,
                "num_workers": 4,
                "chunk_size": 16,
                # pi05 ignores n_action_steps but the model validation still enforces n_action_steps <= chunk_size
                "n_action_steps": 16,
                "log_freq": 200,
                "seed": 1000,
                "dtype": "float32",
                "freeze_vision_encoder": False,
                "gradient_checkpointing": False,
                "train_expert_only": False,
                "eval_steps": 0,
                "max_eval_samples": 0,
            },
            hyperparameter_model=Pi05HyperParams,
        )

    @classmethod
    def molmoact2(cls) -> LeRobotRecipe:
        return cls(
            recipe_id="molmoact2",
            policy_type="molmoact2",
            # The original weights, not a LeRobot checkpoint (--policy.path), whose state/action widths
            # (14 for the YAM fine-tune) a 16-wide FR3 dataset cannot reuse
            base_model_argument="--policy.checkpoint_path",
            stock_base_checkpoint=CheckpointRef(uri="local:base-models/molmoact2-base"),
            stock_base_source=HubModelSource(
                repo_id="allenai/MolmoAct2",
                revision="e432d85f6e039edca44afb93c262f3084ab72a9c",
            ),
            default_hyperparams={
                "policy": "molmoact2",
                "steps": 20000,
                "batch_size": 16,
                # VLM peak rate under train_mode_vlm=fft. Under lora every group peaks at upstream's fixed 5e-5 and
                # this only sets the cosine floor, as a fraction scheduler_decay_lr (1e-6) / learning_rate
                "learning_rate": 0.00001,
                "save_freq": 5000,
                "num_workers": 4,
                "chunk_size": 30,
                "n_action_steps": 30,
                "log_freq": 200,
                "seed": 1000,
                "dtype": "bfloat16",
                "gradient_checkpointing": True,
                "train_mode_vlm": "lora",
                "setup_type": "bimanual franka fr3 robotic arms",
                "control_mode": "absolute joint pose",
                "eval_steps": 0,
                "max_eval_samples": 0,
            },
            hyperparameter_model=MolmoAct2HyperParams,
        )

    def render(self, spec: JobSpec) -> list[str]:
        hyperparams = spec.hyperparams
        if not isinstance(hyperparams, self.hyperparameter_model):
            raise ValueError(f"recipe {self.recipe_id} cannot render {hyperparams.policy} hyperparameters")
        argv = [
            "lerobot-train",
            f"--policy.type={self.policy_type}",
            f"{self.base_model_argument}=/workspace/base_model",
            "--policy.push_to_hub=false",
            f"--policy.chunk_size={hyperparams.chunk_size}",
            f"--policy.n_action_steps={hyperparams.n_action_steps}",
            "--dataset.repo_id=/workspace/dataset",
            *_episode_arguments(spec.episodes),
            "--output_dir=/workspace/output",
            f"--steps={hyperparams.steps}",
            f"--batch_size={hyperparams.batch_size}",
            # Not --optimizer.lr: on a fresh start lerobot replaces the optimizer with the policy preset built from this
            f"--policy.optimizer_lr={hyperparams.learning_rate}",
            f"--save_freq={hyperparams.save_freq}",
            f"--num_workers={hyperparams.num_workers}",
            f"--log_freq={hyperparams.log_freq}",
        ]
        if hyperparams.seed is not None:
            argv.append(f"--seed={hyperparams.seed}")
        argv += _eval_arguments(spec, hyperparams)
        match hyperparams:
            case Gr00tHyperParams():
                argv += _gr00t_arguments(hyperparams)
            case Pi05HyperParams():
                argv += _pi05_arguments(hyperparams, quantile_stats=spec.dataset_quantile_stats)
            case MolmoAct2HyperParams():
                argv += _molmoact2_arguments(hyperparams, quantile_stats=spec.dataset_quantile_stats)
            case _:
                assert_never(hyperparams)
        if spec.tracking is not None:
            argv += _tracking_arguments(spec.tracking)
        return argv


def _gr00t_arguments(hyperparams: Gr00tHyperParams) -> list[str]:
    return [
        f"--policy.tune_top_llm_layers={hyperparams.tune_top_llm_layers}",
        f"--policy.dtype={hyperparams.dtype}",
        # lerobot_train.py never propagates --steps to the policy's deprecated max_steps field,
        # which drives warmup (num_warmup_steps = ceil(max_steps * warmup_ratio))
        f"--policy.max_steps={hyperparams.steps}",
        "--dataset.image_transforms.enable=true",
        f"--dataset.image_transforms.tfs={json.dumps(_GR00T_IMAGE_TRANSFORMS)}",
    ]


def _normalization_argument(*, quantile_stats: bool) -> str:
    # Use pi05's stock QUANTILES normalization only when the dataset's meta/stats.json has
    # genuine q01/q99 (see dataset_quantile_stats); otherwise fall back to mean/std, which
    # every LeRobot dataset already has computed, to avoid pi05's own degenerate-stats error
    normalization = _QUANTILE_NORMALIZATION if quantile_stats else _MEAN_STD_NORMALIZATION
    return f"--policy.normalization_mapping={json.dumps(normalization)}"


def _pi05_arguments(hyperparams: Pi05HyperParams, *, quantile_stats: bool) -> list[str]:
    return [
        _normalization_argument(quantile_stats=quantile_stats),
        f"--policy.dtype={hyperparams.dtype}",
        f"--policy.freeze_vision_encoder={_flag(hyperparams.freeze_vision_encoder)}",
        f"--policy.gradient_checkpointing={_flag(hyperparams.gradient_checkpointing)}",
        f"--policy.train_expert_only={_flag(hyperparams.train_expert_only)}",
    ]


def _molmoact2_arguments(hyperparams: MolmoAct2HyperParams, *, quantile_stats: bool) -> list[str]:
    return [
        _normalization_argument(quantile_stats=quantile_stats),
        f"--policy.dtype={hyperparams.dtype}",
        f"--policy.gradient_checkpointing={_flag(hyperparams.gradient_checkpointing)}",
        f"--policy.train_mode_vlm={hyperparams.train_mode_vlm}",
        f"--policy.setup_type={hyperparams.setup_type}",
        f"--policy.control_mode={hyperparams.control_mode}",
        # Upstream's cosine decays over a fixed 24k steps unless told the run's length
        f"--policy.scheduler_decay_steps={hyperparams.steps}",
        "--policy.action_mode=continuous",
        "--policy.num_flow_timesteps=8",
        "--policy.freeze_embedding=true",
        # Upstream never normalizes the gripper channels, so the dataset must already keep them within [-1, 1]
        "--policy.normalize_gripper=false",
        "--policy.enable_knowledge_insulation=false",
    ]


def _flag(value: bool) -> str:
    return "true" if value else "false"


def _episode_arguments(episodes: tuple[int, ...] | None) -> list[str]:
    if episodes is None:
        return []
    return [f"--dataset.episodes=[{','.join(str(index) for index in episodes)}]"]


def _eval_arguments(spec: JobSpec, hyperparams: LeRobotCommonHyperParams) -> list[str]:
    arguments = []
    if spec.split is not None and spec.split.eval:
        # repr round-trips the exact float assign_split computed the per-task eval counts with
        arguments.append(f"--dataset.eval_split={spec.split.eval_fraction!r}")
    if hyperparams.eval_steps:
        arguments += [
            f"--eval_steps={hyperparams.eval_steps}",
            f"--max_eval_samples={hyperparams.max_eval_samples}",
            # lerobot builds the eval DataLoader with the train one's worker options; persistent, its
            # spawned workers outlive the first eval and double resident workers for the rest of the
            # run, which OOM-killed 2-GPU GR00T jobs. Non-persistent, train workers respawn per epoch
            "--persistent_workers=false",
        ]
    return arguments


def _tracking_arguments(tracking: JobTracking) -> list[str]:
    return [
        "--trackio.enable=true",
        f"--trackio.project={tracking.project}",
        # lerobot resumes with resume=allow from a checkpoint that stored this name, else starts the run anew
        f"--trackio.run_name={tracking.run_name}",
        # Checkpoints already live locally or in S3
        "--trackio.disable_artifact=true",
        # Captured output lands under the store's media folder, which is not staged; the job log already has it
        "--trackio.capture_console=false",
    ]

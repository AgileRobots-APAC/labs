from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from pipeline_artifacts.manifest import parse_files
from pipeline_configs.gr00t_base_config import BASE_CONFIG_FILES

from training.domain.models import CHECKPOINT_FILES
from training.trainer.checkpoints import (
    BaseConfigSource,
    CheckpointStager,
    base_config_failure,
    mark_run_complete,
    resume_arguments,
)


def trainer_checkpoint(root: Path, step: int, complete: bool = True) -> Path:
    checkpoint = root / "checkpoints" / str(step)
    (checkpoint / "pretrained_model").mkdir(parents=True)
    (checkpoint / "weights.safetensors").write_text(f"weights-{step}")
    if complete:
        (checkpoint / "pretrained_model" / "train_config.json").write_text("{}")
        training_state = checkpoint / "training_state"
        training_state.mkdir()
        for name in (
            "optimizer_param_groups.json",
            "optimizer_state.safetensors",
            "rng_state.safetensors",
            "scheduler_state.json",
            "training_step.json",
        ):
            (training_state / name).write_text("{}")
    return checkpoint


def test_stager_requires_stable_checkpoint_and_preserves_symlinks(tmp_path) -> None:
    trainer = tmp_path / "trainer"
    run = tmp_path / "run"
    checkpoint = trainer_checkpoint(trainer, 10)
    (checkpoint / "last-weights").symlink_to("weights.safetensors")
    stager = CheckpointStager(trainer, run)

    assert stager.stage_available() == []
    assert stager.stage_available() == [10]

    committed = run / "checkpoints" / "10"
    assert (committed / ".checkpoint_complete").is_file()
    assert (committed / "last-weights").is_symlink()


def test_a_committed_checkpoint_lists_the_sha256_of_each_regular_payload_file(tmp_path) -> None:
    trainer = tmp_path / "trainer"
    run = tmp_path / "run"
    checkpoint = trainer_checkpoint(trainer, 10)
    (checkpoint / "last-weights").symlink_to("weights.safetensors")
    stager = CheckpointStager(trainer, run)
    stager.stage_available()
    stager.stage_available()

    committed = run / "checkpoints" / "10"
    files = parse_files((committed / CHECKPOINT_FILES).read_bytes())

    assert [file.path for file in files] == sorted(
        path.relative_to(checkpoint).as_posix()
        for path in checkpoint.rglob("*")
        if path.is_file() and not path.is_symlink()
    )
    weights = next(file for file in files if file.path == "weights.safetensors")
    assert (weights.size, weights.sha256) == (len(b"weights-10"), hashlib.sha256(b"weights-10").hexdigest())


def gr00t_base_model(root: Path) -> BaseConfigSource:
    for name in BASE_CONFIG_FILES:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(f'{{"file": "{name}"}}')
    (root / "model-00001-of-00002.safetensors").write_text("base weights")
    return BaseConfigSource(root, BASE_CONFIG_FILES)


def test_a_checkpoint_bundles_the_base_model_config_files_but_not_its_weights(tmp_path) -> None:
    trainer = tmp_path / "trainer"
    run = tmp_path / "run"
    trainer_checkpoint(trainer, 10)
    stager = CheckpointStager(trainer, run, base_config_source=gr00t_base_model(tmp_path / "base_model"))
    stager.stage_available()
    stager.stage_available()

    committed = run / "checkpoints" / "10"
    bundled = committed / "pretrained_model" / "base_model_config"
    assert sorted(path.name for path in bundled.iterdir()) == sorted(BASE_CONFIG_FILES)
    assert (bundled / "statistics.json").read_text() == '{"file": "statistics.json"}'
    listed = {file.path for file in parse_files((committed / CHECKPOINT_FILES).read_bytes())}
    assert {f"pretrained_model/base_model_config/{name}" for name in BASE_CONFIG_FILES} <= listed


def test_a_base_model_missing_a_config_file_is_refused_before_any_checkpoint(tmp_path) -> None:
    base_model = gr00t_base_model(tmp_path / "base_model")
    (base_model.base_model / "embodiment_id.json").unlink()

    with pytest.raises(ValueError, match=r"base_model: lacks embodiment_id\.json"):
        CheckpointStager(tmp_path / "trainer", tmp_path / "run", base_config_source=base_model)


def test_a_complete_base_model_is_no_launch_failure(tmp_path) -> None:
    assert base_config_failure(gr00t_base_model(tmp_path / "base_model")) is None


def test_a_base_model_missing_config_files_is_a_launch_failure_naming_them(tmp_path) -> None:
    base_model = gr00t_base_model(tmp_path / "base_model")
    (base_model.base_model / "statistics.json").unlink()
    (base_model.base_model / "embodiment_id.json").unlink()

    assert base_config_failure(base_model) == "base_model: lacks statistics.json, embodiment_id.json"


def test_final_sweep_commits_checkpoint_created_during_process_exit(tmp_path) -> None:
    trainer = tmp_path / "trainer"
    run = tmp_path / "run"
    trainer_checkpoint(trainer, 20)
    stager = CheckpointStager(trainer, run)

    assert stager.stage_available() == []
    assert stager.stage_final() == [20]
    assert (run / "checkpoints" / "20" / ".checkpoint_complete").is_file()


def test_stager_does_not_commit_stable_checkpoint_without_optimizer_state(tmp_path) -> None:
    trainer = tmp_path / "trainer"
    run = tmp_path / "run"
    checkpoint = trainer_checkpoint(trainer, 20)
    (checkpoint / "training_state" / "optimizer_state.safetensors").unlink()
    stager = CheckpointStager(trainer, run)

    assert stager.stage_available() == []
    assert stager.stage_available() == []
    assert not (run / "checkpoints" / "20").exists()


def test_resume_uses_previous_committed_step_when_highest_is_partial(tmp_path) -> None:
    run = tmp_path / "run"
    committed = trainer_checkpoint(run, 10)
    (committed / ".checkpoint_complete").touch()
    trainer_checkpoint(run, 20, complete=False)

    assert resume_arguments(run) == [
        "--resume=true",
        f"--config_path={committed / 'pretrained_model' / 'train_config.json'}",
    ]


def test_resume_fails_when_checkpoint_tree_has_no_valid_candidate(tmp_path) -> None:
    run = tmp_path / "run"
    trainer_checkpoint(run, 20, complete=False)

    with pytest.raises(RuntimeError, match="no valid committed checkpoint"):
        resume_arguments(run)


def test_run_complete_marker_requires_successful_trainer_exit(tmp_path) -> None:
    run = tmp_path / "run"

    mark_run_complete(run, trainer_exit_code=137)
    assert not (run / ".run_complete").exists()

    mark_run_complete(run, trainer_exit_code=0)
    assert (run / ".run_complete").is_file()

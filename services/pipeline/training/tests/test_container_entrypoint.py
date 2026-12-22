from __future__ import annotations

import io
import json
import logging
import os
import signal
import sqlite3
import sys
import textwrap
from contextlib import closing
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest
from lerobot_fixture import HYPERPARAMS
from pipeline_configs.gr00t_base_config import BASE_CONFIG_FILES
from pipeline_configs.molmoact2_base_config import BASE_CONFIG_FILES as MOLMOACT2_BASE_CONFIG_FILES

from training.domain.models import JobSpec
from training.launch_document import LaunchDocument, LaunchDocumentRefused, encode_launch_document
from training.trainer.checkpoints import BaseConfigSource
from training.trainer.policy import TrainerProgress, build_trainer_command
from training.trainer.runtime import (
    _record_output,
    base_config_source,
    cgroup_memory_peak_bytes,
    fetch_launch_document,
    installed_beside,
    prepare_batch_workspace,
    run_container_training,
    start_trainer_process,
    validate_spec_version,
)
from training.trainer.trainer_version import trainer_version_failure


class FakeProcess:
    def __init__(self, stdout: str, exit_code: int = 0) -> None:
        self.stdout = io.StringIO(stdout)
        self._polls = iter([None, exit_code])
        self._exit_code = exit_code

    def poll(self) -> int | None:
        return next(self._polls, self._exit_code)

    def wait(self) -> int:
        return self._exit_code


@pytest.fixture(autouse=True)
def no_host_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("training.trainer.runtime.nvidia_smi_memory_used_mib", lambda: None)
    monkeypatch.setattr("training.trainer.runtime.cgroup_memory_peak_bytes", lambda: None)


def write_checkpoint(root: Path, step: int) -> Path:
    checkpoint = root / "checkpoints" / str(step)
    (checkpoint / "pretrained_model").mkdir(parents=True)
    (checkpoint / "pretrained_model" / "train_config.json").write_text("{}")
    (checkpoint / "weights.safetensors").write_text("weights")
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


def test_progress_extraction_is_tolerant_and_requires_step() -> None:
    assert TrainerProgress(log_freq=200).observe("Step 12 loss=0.25 lr=1e-4") == {
        "event": "step",
        "step": 12,
        "loss": 0.25,
        "lr": 0.0001,
    }
    assert TrainerProgress(log_freq=200).observe("loading model loss=unknown") is None


def test_progress_extraction_reads_lerobot_metrics_line() -> None:
    line = "INFO step:800 smpl:102K ep:243 epch:0.59 loss:0.068 grdn:1.234 lr:2.8e-05 updt_s:0.4 data_s:0.01"

    assert TrainerProgress(log_freq=200).observe(line) == {
        "event": "step",
        "step": 800,
        "loss": 0.068,
        "grad_norm": 1.234,
        "lr": 2.8e-05,
        "epoch": 0.59,
    }


def test_step_events_carry_the_run_total_when_known() -> None:
    tracker = TrainerProgress(log_freq=200, total_steps=30000)

    assert tracker.observe("step:800 loss:0.05") == {"event": "step", "step": 800, "total": 30000, "loss": 0.05}
    assert tracker.observe("Checkpoint policy after step 1000") == {"event": "checkpoint", "step": 1000}


def test_progress_counts_through_steps_lerobot_prints_rounded() -> None:
    tracker = TrainerProgress(log_freq=200)
    steps = [tracker.observe(f"step:{rendered} loss:0.05")["step"] for rendered in ("800", "1K", "1K", "1K", "2K")]

    # format_big_number collapses 1000..1999 onto "1K"; counting log_freq apart keeps them distinct
    assert steps == [800, 1000, 1200, 1400, 1600]


def test_checkpoint_line_reanchors_the_step_count() -> None:
    tracker = TrainerProgress(log_freq=200)
    tracker.observe("step:9K loss:0.05")

    assert tracker.observe("Checkpoint policy after step 10000") == {"event": "checkpoint", "step": 10000}
    assert tracker.observe("step:10K loss:0.04")["step"] == 10200


def test_eval_loss_line_is_an_eval_event_not_a_metricless_step() -> None:
    line = "INFO 2026-09-24 12:00:00 ot_train.py:637 step 10000: eval_loss=0.1234"

    assert TrainerProgress(log_freq=200).observe(line) == {"event": "eval", "step": 10000, "loss": 0.1234}


def test_eval_line_reanchors_the_step_count_with_its_exact_step() -> None:
    tracker = TrainerProgress(log_freq=200)
    tracker.observe("step:9K loss:0.05")

    tracker.observe("step 10000: eval_loss=0.2")

    assert tracker.observe("step:10K loss:0.04")["step"] == 10200


def test_trainer_command_uses_accelerate_only_for_multiple_gpus() -> None:
    argv = ["lerobot-train", "--steps=20"]

    assert build_trainer_command(argv, gpu_count=1) == argv
    assert build_trainer_command(argv, gpu_count=4) == [
        "accelerate",
        "launch",
        "--multi_gpu",
        "--num_processes=4",
        "--num_machines=1",
        "--no_python",
        *argv,
    ]


def test_entrypoint_resumes_stages_final_checkpoint_and_marks_run_complete(tmp_path, caplog) -> None:
    run = tmp_path / "run"
    trainer_output = tmp_path / "output"
    prior = write_checkpoint(run, 10)
    (prior / ".checkpoint_complete").touch()
    write_checkpoint(trainer_output, 20)
    launched: list[list[str]] = []

    def start(argv: list[str]) -> FakeProcess:
        launched.append(argv)
        return FakeProcess("noise\nStep 20 loss=0.1 lr=2.5e-5\n")

    with caplog.at_level(logging.INFO, logger="training.trainer.runtime"):
        exit_code = run_container_training(
            ["lerobot-train", "--steps=20"],
            run=run,
            trainer_output=trainer_output,
            start_process=start,
            gpu_count=4,
            batch_size=2,
            total_steps=20,
            poll_interval_seconds=0,
            sample_shm_used_bytes=iter([1024, 4096, 2048]).__next__,
            sample_gpu_memory_used_mib=iter([(10, 10, 10, 10), (66800, 512, 70000, 1), None]).__next__,
            read_peak_container_memory_bytes=lambda: 99873845248,
        )

    assert exit_code == 0
    assert launched == [
        [
            "lerobot-train",
            "--steps=20",
            "--resume=true",
            f"--config_path={prior / 'pretrained_model' / 'train_config.json'}",
        ]
    ]
    assert (run / "checkpoints" / "20" / ".checkpoint_complete").is_file()
    assert (run / ".run_complete").is_file()
    [event] = [json.loads(line) for line in (run / "progress.jsonl").read_text().splitlines()]
    assert (event["step"], event["total"]) == (20, 20)
    measurements = json.loads((run / "measurements.json").read_text())
    assert measurements["peak_shm_used_bytes"] == 4096
    assert measurements["peak_gpu_memory_used_mib"] == [66800, 512, 70000, 10]
    assert measurements["peak_container_memory_bytes"] == 99873845248
    assert measurements["final_checkpoint_step"] == 20
    assert measurements["final_checkpoint_bytes"] > 0
    assert measurements["gpu_count"] == 4
    assert measurements["batch_size_per_gpu"] == 2
    assert measurements["effective_batch_size"] == 8
    config_path = prior / "pretrained_model" / "train_config.json"
    assert f"Resuming training from checkpoint config {config_path}" in caplog.messages
    assert f"Staged committed checkpoint step 20 under {run / 'checkpoints'}" in caplog.messages
    assert (
        f"Trainer exited with code 0; recorded artifacts under {run}; peak shared memory was 4096 bytes"
        in caplog.messages
    )


def test_container_training_records_null_gpu_and_container_memory_and_warns_when_never_sampled(
    tmp_path, caplog
) -> None:
    run = tmp_path / "run"

    with caplog.at_level(logging.WARNING, logger="training.trainer.runtime"):
        run_container_training(
            ["lerobot-train"],
            run=run,
            trainer_output=tmp_path / "output",
            start_process=lambda argv: FakeProcess(""),
            poll_interval_seconds=0,
            sample_shm_used_bytes=lambda: 0,
            sample_gpu_memory_used_mib=lambda: None,
        )

    measurements = json.loads((run / "measurements.json").read_text())
    assert measurements["peak_gpu_memory_used_mib"] is None
    assert measurements["peak_container_memory_bytes"] is None
    assert any("peak GPU memory was not recorded" in message for message in caplog.messages)
    assert any("peak container memory was not recorded" in message for message in caplog.messages)


def test_cgroup_memory_peak_reads_bytes_and_gives_none_when_missing_or_malformed(tmp_path) -> None:
    peak = tmp_path / "memory.peak"
    peak.write_text("99873845248\n")
    assert cgroup_memory_peak_bytes(peak) == 99873845248
    peak.write_text("max\n")
    assert cgroup_memory_peak_bytes(peak) is None
    assert cgroup_memory_peak_bytes(tmp_path / "missing") is None


def test_container_training_bundles_the_base_model_config_into_each_checkpoint(tmp_path) -> None:
    run = tmp_path / "run"
    trainer_output = tmp_path / "output"
    write_checkpoint(trainer_output, 20)
    base_model = tmp_path / "base_model"
    base_model.mkdir()
    for name in BASE_CONFIG_FILES:
        (base_model / name).write_text("{}")

    run_container_training(
        ["lerobot-train"],
        run=run,
        trainer_output=trainer_output,
        start_process=lambda argv: FakeProcess(""),
        base_config_source=BaseConfigSource(base_model, BASE_CONFIG_FILES),
        poll_interval_seconds=0,
        sample_shm_used_bytes=iter([0, 0, 0]).__next__,
    )

    bundled = run / "checkpoints" / "20" / "pretrained_model" / "base_model_config"
    assert sorted(path.name for path in bundled.iterdir()) == sorted(BASE_CONFIG_FILES)


def test_container_training_refuses_an_incomplete_base_model_before_launching_the_trainer(tmp_path) -> None:
    base_model = tmp_path / "base_model"
    base_model.mkdir()
    launched: list[list[str]] = []

    with pytest.raises(ValueError, match=r"lacks config\.json"):
        run_container_training(
            ["lerobot-train"],
            run=tmp_path / "run",
            trainer_output=tmp_path / "output",
            start_process=lambda argv: launched.append(argv) or FakeProcess(""),
            base_config_source=BaseConfigSource(base_model, BASE_CONFIG_FILES),
            poll_interval_seconds=0,
        )

    assert launched == []


def _spec(recipe_id: str, base_checkpoint: str | None) -> JobSpec:
    return JobSpec.model_validate(
        {
            "job_id": "job-01k4x4jj6f6n1w40e3y4gg7v9d",
            "recipe_id": recipe_id,
            "backend": "local",
            "dataset": {"type": "stored", "uri": "local:dataset", "manifest_digest": "sha256:" + "d" * 64},
            "policy_interface_digest": "sha256:" + "e" * 64,
            "base_checkpoint": {"uri": base_checkpoint} if base_checkpoint else None,
            "output": {"uri": "local:output"},
            "hyperparams": HYPERPARAMS,
            "contract": {"content": {}, "digest": "sha256:contract"},
            "image_digest": "image@sha256:digest",
            "trainer_version": "lerobot==0.7.0",
        }
    )


@pytest.mark.parametrize(
    ("recipe_id", "base_checkpoint", "bundled_files"),
    [
        ("gr00t", "local:base-models/gr00t-n1.7-3b", BASE_CONFIG_FILES),
        ("molmoact2", "local:base-models/molmoact2-base", MOLMOACT2_BASE_CONFIG_FILES),
        ("pi05", "local:base-models/pi05-base", None),
        ("gr00t", None, None),
    ],
)
def test_a_bundling_recipe_with_a_base_model_bundles_its_own_config_files(
    recipe_id, base_checkpoint, bundled_files
) -> None:
    base_model = Path("/workspace/base_model")
    expected = None if bundled_files is None else BaseConfigSource(base_model, bundled_files)

    assert base_config_source(_spec(recipe_id, base_checkpoint), base_model) == expected


def test_a_job_whose_base_model_was_not_staged_bundles_nothing() -> None:
    assert base_config_source(_spec("gr00t", "local:base-models/gr00t-n1.7-3b"), None) is None


def test_entrypoint_logs_fresh_start_with_checkpoint_root(tmp_path, caplog) -> None:
    run = tmp_path / "run"

    with caplog.at_level(logging.INFO, logger="training.trainer.runtime"):
        run_container_training(
            ["lerobot-train", "--steps=20"],
            run=run,
            trainer_output=tmp_path / "output",
            start_process=lambda argv: FakeProcess(""),
            poll_interval_seconds=0,
            sample_shm_used_bytes=iter([0, 0, 0]).__next__,
        )

    checkpoints_root = run / "checkpoints"
    assert f"No committed checkpoint found under {checkpoints_root}; starting training from scratch" in caplog.messages


@pytest.mark.parametrize("version", ["3", "5", '"4"'])
def test_entrypoint_rejects_a_spec_version_outside_its_range_before_launch(tmp_path, version: str) -> None:
    spec_path = tmp_path / "job_spec.json"
    spec_path.write_text(f'{{"spec_version":{version}}}')

    with pytest.raises(RuntimeError, match="supports spec_version 4 to 4, got"):
        validate_spec_version(spec_path)


def installed(versions: dict[str, str]):
    def version(package: str) -> str:
        if package not in versions:
            raise PackageNotFoundError(package)
        return versions[package]

    return version


def test_a_trainer_matching_the_pinned_version_starts() -> None:
    assert trainer_version_failure("lerobot==0.7.0", installed({"lerobot": "0.7.0"})) is None


@pytest.mark.parametrize(
    ("pinned", "versions", "reason"),
    [
        ("lerobot==0.7.0", {"lerobot": "0.6.1"}, "trainer_version: job pins lerobot==0.7.0, image installs 0.6.1"),
        ("lerobot==0.7.0", {}, "trainer_version: job pins lerobot==0.7.0, image does not install lerobot"),
        ("lerobot", {"lerobot": "0.7.0"}, "trainer_version: 'lerobot' is not <package>==<version>"),
    ],
)
def test_a_trainer_not_matching_the_pinned_version_is_refused(pinned, versions, reason) -> None:
    assert trainer_version_failure(pinned, installed(versions)) == reason


def trainer_venv(tmp_path: Path, monkeypatch, interpreter: str) -> None:
    bin_dir = tmp_path / "trainer-venv" / "bin"
    bin_dir.mkdir(parents=True)
    for name, body in (("lerobot-train", "exit 0"), ("python", interpreter)):
        script = bin_dir / name
        script.write_text(f"#!/bin/sh\n{body}\n")
        script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


def test_installed_versions_come_from_the_trainer_executable_s_interpreter(tmp_path, monkeypatch) -> None:
    trainer_venv(tmp_path, monkeypatch, f'exec "{sys.executable}" "$@"')

    assert installed_beside("lerobot-train")("pytest") == pytest.__version__


def test_a_package_the_trainer_s_interpreter_lacks_is_not_installed(tmp_path, monkeypatch) -> None:
    trainer_venv(tmp_path, monkeypatch, f'exec "{sys.executable}" "$@"')

    with pytest.raises(PackageNotFoundError):
        installed_beside("lerobot-train")("no-such-package-installed")


def test_a_trainer_executable_missing_from_path_installs_nothing(monkeypatch) -> None:
    monkeypatch.setenv("PATH", "")

    with pytest.raises(PackageNotFoundError):
        installed_beside("lerobot-train")("lerobot")


def test_a_broken_trainer_interpreter_is_not_mistaken_for_a_missing_package(tmp_path, monkeypatch) -> None:
    trainer_venv(tmp_path, monkeypatch, "echo boom >&2; exit 1")

    with pytest.raises(RuntimeError, match="boom"):
        installed_beside("lerobot-train")("lerobot")


def test_batch_workspace_materializes_refs_and_rewrites_recipe_paths(tmp_path) -> None:
    spec = JobSpec.model_validate(
        {
            "job_id": "job-01k4x4jj6f6n1w40e3y4gg7v9d",
            "recipe_id": "gr00t",
            "backend": "aws_batch",
            "dataset": {"type": "stored", "uri": "s3:bucket/dataset", "manifest_digest": "sha256:" + "d" * 64},
            "policy_interface_digest": "sha256:" + "e" * 64,
            "base_checkpoint": {"uri": "s3:bucket/base"},
            "output": {"uri": "s3:bucket/published/output"},
            "hyperparams": HYPERPARAMS,
            "contract": {"content": {}, "digest": "sha256:contract"},
            "image_digest": "image@sha256:digest",
            "trainer_version": "lerobot==0.7.0",
        }
    )
    calls: list[str] = []

    def resolve(ref: str, root: Path) -> str:
        calls.append(ref)
        relative = "dataset" if "dataset" in ref else "base"
        (root / relative).mkdir(parents=True)
        return relative

    workspace = prepare_batch_workspace(
        spec,
        [
            "lerobot-train",
            "--dataset.repo_id=/workspace/dataset",
            "--policy.base_model_path=/workspace/base_model",
            "--output_dir=/workspace/output",
        ],
        tmp_path,
        resolve,
    )

    assert calls == ["s3:bucket/dataset", "s3:bucket/base"]
    assert workspace.dataset == workspace.staging_root / "dataset"
    assert workspace.base_model == workspace.staging_root / "base"
    assert workspace.argv == [
        "lerobot-train",
        f"--dataset.repo_id={workspace.staging_root / 'dataset'}",
        f"--policy.base_model_path={workspace.staging_root / 'base'}",
        f"--output_dir={workspace.trainer_output}",
    ]
    assert JobSpec.model_validate_json(workspace.spec_path.read_text()) == spec


def write_tracking_database(store: Path, *steps: int) -> Path:
    store.mkdir(parents=True, exist_ok=True)
    database = store / "labs-training.db"
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS metrics (step INTEGER)")
        connection.executemany("INSERT INTO metrics VALUES (?)", [(step,) for step in steps])
        connection.commit()
    return database


def test_each_committed_checkpoint_is_synced_with_a_copy_of_the_tracking_store(tmp_path) -> None:
    run, store = tmp_path / "run", tmp_path / "trackio"
    write_checkpoint(tmp_path / "output", 20)
    store_staged_at_upload: list[bool] = []

    def start(argv: list[str]) -> ManyPollsProcess:
        write_tracking_database(store, 20)
        return ManyPollsProcess(live_polls=3)

    class FakeRunSync:
        def restore(self, run: Path) -> None:
            pass

        def upload(self, run: Path, *, complete: bool) -> None:
            store_staged_at_upload.append((run / "trackio" / "labs-training.db").is_file())

    run_container_training(
        ["lerobot-train"],
        run=run,
        trainer_output=tmp_path / "output",
        tracking_store=store,
        start_process=start,
        poll_interval_seconds=0,
        sync_interval_seconds=0,
        sample_shm_used_bytes=lambda: 0,
        run_sync=FakeRunSync(),
    )

    # The checkpoint commits once seen stable on the second poll, well before the run ends
    assert store_staged_at_upload == [False, True, True, True]


def test_a_run_that_fails_before_any_checkpoint_still_stages_its_tracking_store(tmp_path) -> None:
    run, store = tmp_path / "run", tmp_path / "trackio"

    def start(argv: list[str]) -> FakeProcess:
        write_tracking_database(store, 5)
        return FakeProcess("", exit_code=1)

    run_container_training(
        ["lerobot-train"],
        run=run,
        trainer_output=tmp_path / "output",
        tracking_store=store,
        start_process=start,
        poll_interval_seconds=0,
        sample_shm_used_bytes=lambda: 0,
    )

    assert (run / "trackio" / "labs-training.db").is_file()


def test_a_resumed_run_logs_into_the_tracking_store_staged_with_its_checkpoints_up_to_the_resumed_step(
    tmp_path,
) -> None:
    run, store = tmp_path / "run", tmp_path / "trackio"
    prior = write_checkpoint(run, 10)
    (prior / ".checkpoint_complete").touch()
    # Staged at exit, after steps the resumed run will log again
    write_tracking_database(run / "trackio", 10, 15)
    store_at_launch: list[list[int]] = []

    def start(argv: list[str]) -> FakeProcess:
        with closing(sqlite3.connect(store / "labs-training.db")) as connection:
            store_at_launch.append([step for (step,) in connection.execute("SELECT step FROM metrics")])
        return FakeProcess("")

    run_container_training(
        ["lerobot-train"],
        run=run,
        trainer_output=tmp_path / "output",
        tracking_store=store,
        start_process=start,
        poll_interval_seconds=0,
        sample_shm_used_bytes=lambda: 0,
    )

    assert store_at_launch == [[10]]


def test_a_fresh_start_drops_a_tracking_store_left_by_an_earlier_attempt(tmp_path) -> None:
    store = tmp_path / "trackio"
    write_tracking_database(store, 5)
    store_at_launch: list[bool] = []

    def start(argv: list[str]) -> FakeProcess:
        store_at_launch.append((store / "labs-training.db").exists())
        return FakeProcess("")

    run_container_training(
        ["lerobot-train"],
        run=tmp_path / "run",
        trainer_output=tmp_path / "output",
        tracking_store=store,
        start_process=start,
        poll_interval_seconds=0,
        sample_shm_used_bytes=lambda: 0,
    )

    assert store_at_launch == [False]


def test_container_training_restores_and_syncs_remote_run(tmp_path) -> None:
    calls: list[str] = []

    class FakeRunSync:
        def restore(self, run: Path) -> None:
            calls.append("restore")

        def upload(self, run: Path, *, complete: bool) -> None:
            calls.append(f"upload:{complete}")

    run_container_training(
        ["lerobot-train"],
        run=tmp_path / "run",
        trainer_output=tmp_path / "output",
        start_process=lambda argv: FakeProcess(""),
        poll_interval_seconds=0,
        sample_shm_used_bytes=iter([0, 0, 0]).__next__,
        run_sync=FakeRunSync(),
    )

    assert calls == ["restore", "upload:False", "upload:True"]


class ManyPollsProcess:
    def __init__(self, live_polls: int) -> None:
        self.stdout = io.StringIO("")
        self._polls = iter([None] * live_polls + [0])

    def poll(self) -> int | None:
        return next(self._polls)

    def wait(self) -> int:
        return 0


def test_periodic_sync_is_throttled_below_the_liveness_poll_rate(tmp_path) -> None:
    calls: list[str] = []

    class FakeRunSync:
        def restore(self, run: Path) -> None:
            calls.append("restore")

        def upload(self, run: Path, *, complete: bool) -> None:
            calls.append(f"upload:{complete}")

    # ticks 1s apart; only the first (t=0) and the one crossing the 30s interval (t=31) should sync
    clock = iter([float(second) for second in range(40)])

    run_container_training(
        ["lerobot-train"],
        run=tmp_path / "run",
        trainer_output=tmp_path / "output",
        start_process=lambda argv: ManyPollsProcess(live_polls=35),
        poll_interval_seconds=0,
        sync_interval_seconds=30,
        sample_shm_used_bytes=lambda: 0,
        run_sync=FakeRunSync(),
        monotonic=clock.__next__,
    )

    assert calls == ["restore", "upload:False", "upload:False", "upload:True"]


def test_a_failed_periodic_sync_leaves_training_running_and_retries_next_interval(tmp_path, caplog) -> None:
    calls: list[str] = []

    class FlakyRunSync:
        def restore(self, run: Path) -> None:
            pass

        def upload(self, run: Path, *, complete: bool) -> None:
            calls.append(f"upload:{complete}")
            if len(calls) == 1:
                raise ConnectionError("S3 unreachable")

    clock = iter([float(second) for second in range(40)])

    with caplog.at_level(logging.WARNING):
        exit_code = run_container_training(
            ["lerobot-train"],
            run=tmp_path / "run",
            trainer_output=tmp_path / "output",
            start_process=lambda argv: ManyPollsProcess(live_polls=35),
            poll_interval_seconds=0,
            sync_interval_seconds=30,
            sample_shm_used_bytes=lambda: 0,
            run_sync=FlakyRunSync(),
            monotonic=clock.__next__,
        )

    assert exit_code == 0
    assert calls == ["upload:False", "upload:False", "upload:True"]
    assert "Periodic run sync failed" in caplog.text


def test_the_trainer_sees_the_runtime_s_variables_on_top_of_the_container_environment(monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "from-the-container")
    show = "import os; print(os.environ['TRACKIO_DIR'], os.environ['HF_TOKEN'])"

    process = start_trainer_process([sys.executable, "-c", show], environment={"TRACKIO_DIR": "/scratch/trackio"})

    assert process.wait() == 0
    assert process.stdout is not None
    assert process.stdout.read().split() == ["/scratch/trackio", "from-the-container"]


def test_a_non_utf8_byte_in_trainer_output_is_replaced_instead_of_ending_the_read() -> None:
    emit = "import sys; sys.stdout.buffer.write(b'bad \\xff byte\\nafter\\n')"

    process = start_trainer_process([sys.executable, "-c", emit], environment={})

    assert process.wait() == 0
    assert process.stdout is not None
    assert process.stdout.read().splitlines() == ["bad \ufffd byte", "after"]


class FlakyTracker:
    def __init__(self, failing: set[str]) -> None:
        self._failing = failing

    def observe(self, line: str) -> dict[str, object] | None:
        if line.strip() in self._failing:
            raise ValueError(f"cannot parse {line.strip()}")
        return {"event": "step", "line": line.strip()}


def test_trainer_output_is_still_forwarded_and_recorded_after_one_line_fails(tmp_path, capsys, caplog) -> None:
    progress = tmp_path / "run" / "progress.jsonl"

    _record_output(io.StringIO("one\nbroken\nalso broken\nthree\n"), progress, FlakyTracker({"broken", "also broken"}))

    assert capsys.readouterr().out == "one\nbroken\nalso broken\nthree\n"
    assert [json.loads(line)["line"] for line in progress.read_text().splitlines()] == ["one", "three"]
    assert len([message for message in caplog.messages if "Trainer progress not recorded" in message]) == 1


def test_entrypoint_finalizes_a_failed_run_whose_orphaned_subprocess_still_holds_stdout(tmp_path, caplog) -> None:
    # the launcher dies while a grandchild in its own session (like a DataLoader worker under a
    # torchrun rank that the OOM killer took) keeps the stdout pipe open; EOF never comes
    pid_file = tmp_path / "orphan.pid"
    trainer = textwrap.dedent(
        f"""
        import subprocess, sys
        orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        open({str(pid_file)!r}, "w").write(str(orphan.pid))
        print("INFO step:1 loss:0.5", flush=True)
        sys.exit(1)
        """
    )
    run = tmp_path / "run"

    try:
        with caplog.at_level(logging.INFO, logger="training.trainer.runtime"):
            exit_code = run_container_training(
                [sys.executable, "-c", trainer],
                run=run,
                trainer_output=tmp_path / "output",
                start_process=lambda argv: start_trainer_process(argv, environment={}),
                poll_interval_seconds=0.05,
                sample_shm_used_bytes=lambda: 0,
                output_drain_timeout_seconds=0.5,
            )
    finally:
        if pid_file.is_file():
            os.kill(int(pid_file.read_text()), signal.SIGKILL)

    assert exit_code == 1
    assert (run / "measurements.json").is_file()
    assert any("Trainer output still open" in message for message in caplog.messages)
    assert any(message.startswith("Trainer exited with code 1;") for message in caplog.messages)


class FakeLaunchObjects:
    def __init__(self, objects: dict[tuple[str, str], bytes]) -> None:
        self._objects = objects

    def get_object(self, **kwargs: object) -> dict[str, object]:
        return {"Body": io.BytesIO(self._objects[(str(kwargs["Bucket"]), str(kwargs["Key"]))])}


def test_the_batch_job_launches_from_the_document_its_ref_names() -> None:
    document = LaunchDocument(spec=_spec("gr00t", None), argv=("lerobot-train", "--dataset.episodes=[0,1]"))
    content, sha256 = encode_launch_document(document)
    objects = FakeLaunchObjects({("private", ".training/launch/job.json"): content})

    assert fetch_launch_document(objects, "s3:private/.training/launch/job.json", sha256) == document


def test_a_launch_document_that_changed_after_submission_is_refused() -> None:
    content, sha256 = encode_launch_document(LaunchDocument(spec=_spec("gr00t", None), argv=("lerobot-train",)))
    objects = FakeLaunchObjects({("private", "launch/job.json"): content + b" "})

    with pytest.raises(LaunchDocumentRefused, match="sha256"):
        fetch_launch_document(objects, "s3:private/launch/job.json", sha256)


@pytest.mark.parametrize("ref", ["local:/launch/job.json", "s3:private", "s3:private/", "s3:/job.json"])
def test_a_launch_ref_that_names_no_s3_object_is_refused_before_any_read(ref: str) -> None:
    with pytest.raises(LaunchDocumentRefused, match="s3:<bucket>/<key>"):
        fetch_launch_document(FakeLaunchObjects({}), ref, "0" * 64)

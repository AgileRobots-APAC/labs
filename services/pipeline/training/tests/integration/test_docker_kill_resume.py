from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from training.adapters.local_dataset import LocalDatasetManifests
from training.adapters.local_docker import CliDockerEngine, LocalDockerBackend, LocalDockerConfig
from training.domain.models import JobSpec, JobState
from training.recipes.lerobot import LeRobotRecipe

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_KILL_RESUME_TEST") != "1",
    reason="requires developer-controlled testing on an otherwise idle GPU station",
)


def wait_for(
    predicate: Callable[[], bool],
    timeout_seconds: float = 3600,
    abort_reason: Callable[[], str | None] | None = None,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        if abort_reason is not None and (reason := abort_reason()) is not None:
            raise RuntimeError(reason)
        time.sleep(2)
    raise TimeoutError("Kill-resume Docker condition was not reached")


def stopped_job_reason(backend: LocalDockerBackend, job_id: str) -> str | None:
    result = backend.poll(job_id)
    if result.state is JobState.RUNNING:
        return None
    logs = () if result.state is JobState.UNKNOWN else backend.logs(job_id, None).lines
    details = f"\n{'\n'.join(logs)}" if logs else ""
    return f"trainer stopped unexpectedly in state {result.state.value}: {result.reason or 'no reason'}{details}"


def test_docker_kill_resumes_from_last_committed_checkpoint() -> None:
    datasets_root = Path(os.environ["TRAINING_DATASETS_ROOT"])
    artifacts_root = Path(os.environ["TRAINING_ARTIFACTS_ROOT"])
    dataset_name = os.environ["KILL_RESUME_DATASET_NAME"]
    image = os.environ["KILL_RESUME_TRAINING_IMAGE"]
    manifested = LocalDatasetManifests(datasets_root).read(f"local:{dataset_name}")
    recipe_id = os.getenv("KILL_RESUME_RECIPE", "gr00t")
    gpu_device_ids_value = os.getenv("KILL_RESUME_GPU_DEVICE_IDS")
    gpu_device_ids = tuple(gpu_device_ids_value.split(",")) if gpu_device_ids_value else None
    if not os.getenv("HF_TOKEN"):
        pytest.fail("HF_TOKEN must be non-empty for gated trainer dependencies")
    recipe = LeRobotRecipe.gr00t() if recipe_id == "gr00t" else LeRobotRecipe.pi05()
    spec = JobSpec.model_validate(
        {
            "job_id": "job-docker-kill-resume",
            "recipe_id": recipe_id,
            "backend": "local",
            "dataset": {
                "type": "stored",
                "uri": f"local:{dataset_name}",
                "manifest_digest": manifested.manifest_digest,
            },
            "base_checkpoint": recipe.stock_base_checkpoint.model_dump(),
            "output": {"uri": "local:integration/docker-kill-resume"},
            "hyperparams": {
                "policy": recipe.recipe_id,
                "steps": int(os.getenv("KILL_RESUME_STEPS", "100")),
                "batch_size": int(os.getenv("KILL_RESUME_BATCH_SIZE", "1")),
                "learning_rate": float(os.getenv("KILL_RESUME_LEARNING_RATE", "0.0001")),
                "save_freq": int(os.getenv("KILL_RESUME_SAVE_FREQ", "20")),
                "num_workers": int(os.getenv("KILL_RESUME_NUM_WORKERS", "4")),
            },
            "contract": manifested.contract.model_dump(),
            "policy_interface_digest": manifested.policy_interface_digest,
            "image_digest": image,
            "resources": {"gpu_count": int(os.getenv("KILL_RESUME_GPU_COUNT", "1"))},
        }
    )
    engine = CliDockerEngine()
    run = artifacts_root / ".training" / "runs" / spec.job_id
    docker = shutil.which("docker")
    assert docker is not None
    subprocess.run([docker, "rm", "--force", spec.job_id], check=False, capture_output=True)
    if run.exists():
        subprocess.run(
            [
                docker,
                "run",
                "--rm",
                "--entrypoint",
                "rm",
                "--mount",
                f"type=bind,source={run.parent},target=/workspace/runs",
                image,
                "-rf",
                f"/workspace/runs/{spec.job_id}",
            ],
            check=True,
            capture_output=True,
        )
    backend = LocalDockerBackend(
        engine,
        LocalDockerConfig(
            datasets_root,
            artifacts_root,
            oom_score_adj=500,
            gpu_device_ids=gpu_device_ids,
            forward_hf_token=True,
            disable_nccl_p2p=os.getenv("KILL_RESUME_NCCL_P2P_DISABLE") == "1",
        ),
    )

    backend.submit(spec, recipe.render(spec))
    wait_for(
        lambda: any((run / "checkpoints").glob("*/.checkpoint_complete")),
        abort_reason=lambda: stopped_job_reason(backend, spec.job_id),
    )
    engine.kill(spec.job_id)
    wait_for(lambda: backend.poll(spec.job_id).state is not JobState.RUNNING)
    assert not (run / ".run_complete").exists()
    subprocess.run([docker, "rm", spec.job_id], check=True, capture_output=True)

    backend.submit(spec, recipe.render(spec))
    wait_for(
        lambda: backend.poll(spec.job_id).state is JobState.SUCCEEDED,
        abort_reason=lambda: stopped_job_reason(backend, spec.job_id),
    )

    assert (run / ".run_complete").is_file()
    assert (run / "measurements.json").is_file()
    assert len(list((run / "checkpoints").glob("*/.checkpoint_complete"))) >= 2

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from io import TextIOBase
from pathlib import Path
from typing import Any, Protocol

import boto3  # type: ignore[import-untyped]
from pipeline_artifacts import resolve_artifact
from pipeline_artifacts.refs import parse_ref
from pipeline_configs.gr00t_base_config import BASE_CONFIG_FILES as GR00T_BASE_CONFIG_FILES
from pipeline_configs.molmoact2_base_config import BASE_CONFIG_FILES as MOLMOACT2_BASE_CONFIG_FILES

from training.domain.models import (
    CHECKPOINT_COMPLETE,
    MIN_SPEC_VERSION,
    RUN_SYNC_INTERVAL_SECONDS,
    SPEC_VERSION,
    JobSpec,
)
from training.launch_document import LaunchDocument, LaunchDocumentRefused, read_launch_document
from training.trainer.checkpoints import (
    BaseConfigSource,
    CheckpointStager,
    base_config_failure,
    mark_run_complete,
    resumable_checkpoint,
    resume_arguments,
)
from training.trainer.dataset_verification import dataset_integrity_failure, record_launch_failure
from training.trainer.gpu_memory import GpuMemorySample, parse_memory_used_mib
from training.trainer.policy import TrainerProgress, build_trainer_command
from training.trainer.runner import RunMeasurements, TrainerProcess, run_training
from training.trainer.s3_run_sync import S3RunSync
from training.trainer.tracking_store import STAGED_TRACKING_STORE, seed_tracking_store, snapshot_tracking_store
from training.trainer.trainer_version import trainer_version_failure

# The base model config files each recipe's checkpoints bundle; see pipeline_configs.<recipe>_base_config
_BASE_CONFIG_FILES = {"gr00t": GR00T_BASE_CONFIG_FILES, "molmoact2": MOLMOACT2_BASE_CONFIG_FILES}
_LOGGER = logging.getLogger(__name__)
# A longer drain means a surviving grandchild still holds the pipe's write end, so EOF would never come
_OUTPUT_DRAIN_TIMEOUT_SECONDS = 30.0
# Device-wide, so it counts the CUDA context and allocator cache that torch's own peak leaves out
_NVIDIA_SMI_MEMORY_USED = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
# nvidia-smi can block indefinitely on a wedged GPU, which would stall the trainer's liveness poll
_NVIDIA_SMI_TIMEOUT_SECONDS = 10.0
# The kernel's own high-water mark, so an eval spike between two 1 s polls still counts; cgroup v2 only
_CGROUP_MEMORY_PEAK = Path("/sys/fs/cgroup/memory.peak")


class RunSync(Protocol):
    def restore(self, run: Path) -> None: ...

    def upload(self, run: Path, *, complete: bool) -> None: ...


class LaunchObjects(Protocol):
    def get_object(self, **kwargs: object) -> dict[str, Any]: ...


@dataclass(frozen=True)
class BatchWorkspace:
    argv: list[str]
    dataset: Path
    spec_path: Path
    run: Path
    trainer_output: Path
    staging_root: Path
    base_model: Path | None


def base_config_source(spec: JobSpec, base_model: Path | None) -> BaseConfigSource | None:
    files = _BASE_CONFIG_FILES.get(spec.recipe_id)
    if files is None or spec.base_checkpoint is None or base_model is None:
        return None
    return BaseConfigSource(base_model, files)


def validate_spec_version(path: Path) -> None:
    content = json.loads(path.read_text())
    version = content.get("spec_version")
    if not isinstance(version, int) or not MIN_SPEC_VERSION <= version <= SPEC_VERSION:
        supported = f"{MIN_SPEC_VERSION} to {SPEC_VERSION}"
        raise RuntimeError(f"training image supports spec_version {supported}, got {version!r}")


_NOT_INSTALLED_EXIT_CODE = 3
_VERSION_QUERY = f"""
import importlib.metadata, sys
try:
    print(importlib.metadata.version(sys.argv[1]))
except importlib.metadata.PackageNotFoundError:
    sys.exit({_NOT_INSTALLED_EXIT_CODE})
"""


def installed_beside(executable: str) -> Callable[[str], str]:
    """Package versions as seen by the venv that owns `executable` on PATH."""

    # The trainer runs in its own venv (lerobot-training.dockerfile), not this service's
    def version(package: str) -> str:
        found = shutil.which(executable)
        if found is None:
            raise PackageNotFoundError(package)
        query = [str(Path(found).parent / "python"), "-c", _VERSION_QUERY, package]
        result = subprocess.run(query, capture_output=True, text=True, check=False)  # noqa: S603
        if result.returncode == _NOT_INSTALLED_EXIT_CODE:
            raise PackageNotFoundError(package)
        if result.returncode != 0:
            raise RuntimeError(f"cannot query {package} beside {found}: {result.stderr.strip()}")
        return result.stdout.strip()

    return version


class _ThreadOutputCapture:
    def __init__(
        self,
        stream: object | None,
        progress_path: Path,
        tracker: TrainerProgress,
        *,
        drain_timeout_seconds: float,
    ) -> None:
        self._drain_timeout_seconds = drain_timeout_seconds
        self._thread = threading.Thread(target=_record_output, args=(stream, progress_path, tracker), daemon=True)
        self._thread.start()

    def join(self) -> None:
        # Bounded: DataLoader workers of an OOM-killed rank outlive the launcher and keep stdout open forever
        self._thread.join(self._drain_timeout_seconds)
        if self._thread.is_alive():
            _LOGGER.warning(
                "Trainer output still open %gs after the trainer exited; leftover trainer subprocesses "
                "hold it and are stopped when the container exits",
                self._drain_timeout_seconds,
            )


class _FileRunArtifacts:
    def __init__(
        self,
        run: Path,
        trainer_output: Path,
        run_sync: RunSync | None = None,
        *,
        base_config_source: BaseConfigSource | None = None,
        tracking_store: Path | None = None,
        sync_interval_seconds: float = RUN_SYNC_INTERVAL_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._run = run
        self._tracking_store = tracking_store
        self._stager = CheckpointStager(trainer_output, run, base_config_source)
        self._run_sync = run_sync
        self._sync_interval_seconds = sync_interval_seconds
        self._monotonic = monotonic
        self._last_synced_at: float | None = None

    def resume_arguments(self) -> list[str]:
        arguments = resume_arguments(self._run)
        if arguments:
            _LOGGER.info("Resuming training from checkpoint config %s", arguments[1].removeprefix("--config_path="))
        else:
            _LOGGER.info(
                "No committed checkpoint found under %s; starting training from scratch",
                self._run / "checkpoints",
            )
        return arguments

    def stage_available(self) -> None:
        steps = self._stager.stage_available()
        self._log_staged(steps)
        if steps:
            self._stage_tracking_store()
        if self._run_sync is None:
            return
        now = self._monotonic()
        # The 1s liveness poll is far tighter than checkpoint uploads need
        if self._last_synced_at is not None and now - self._last_synced_at < self._sync_interval_seconds:
            return
        self._last_synced_at = now
        try:
            self._run_sync.upload(self._run, complete=False)
        except Exception:
            # finalize's upload decides the run's outcome; a transient S3 error must not end training
            _LOGGER.warning("Periodic run sync failed; retrying next interval", exc_info=True)

    def finalize(self, exit_code: int, measurements: RunMeasurements) -> None:
        self._log_staged(self._stager.stage_final())
        self._stage_tracking_store()
        _write_measurements(self._run, measurements)
        mark_run_complete(self._run, exit_code)
        if self._run_sync is not None:
            self._run_sync.upload(self._run, complete=exit_code == 0)
        level = logging.INFO if exit_code == 0 else logging.ERROR
        _LOGGER.log(
            level,
            "Trainer exited with code %d; recorded artifacts under %s; peak shared memory was %d bytes",
            exit_code,
            self._run,
            measurements.peak_shm_used_bytes,
        )
        if measurements.peak_gpu_memory_used_mib is None:
            _LOGGER.warning("nvidia-smi gave no reading, so peak GPU memory was not recorded in measurements.json")
        if measurements.peak_container_memory_bytes is None:
            _LOGGER.warning("%s was unreadable, so peak container memory was not recorded", _CGROUP_MEMORY_PEAK)

    def _stage_tracking_store(self) -> None:
        # The store lives in container scratch, so a killed or reclaimed job would lose its whole curve
        if self._tracking_store is None:
            return
        staged = self._run / STAGED_TRACKING_STORE
        if snapshot_tracking_store(self._tracking_store, staged):
            _LOGGER.info("Staged Trackio store under %s", staged)

    def _log_staged(self, steps: list[int]) -> None:
        for step in steps:
            _LOGGER.info("Staged committed checkpoint step %d under %s", step, self._run / "checkpoints")


def run_container_training(
    argv: list[str],
    *,
    run: Path,
    trainer_output: Path,
    start_process: Callable[[list[str]], TrainerProcess],
    base_config_source: BaseConfigSource | None = None,
    tracking_store: Path | None = None,
    gpu_count: int = 1,
    batch_size: int | None = None,
    log_freq: int = 0,
    total_steps: int | None = None,
    poll_interval_seconds: float = 1.0,
    sync_interval_seconds: float = RUN_SYNC_INTERVAL_SECONDS,
    sample_shm_used_bytes: Callable[[], int] | None = None,
    sample_gpu_memory_used_mib: Callable[[], GpuMemorySample | None] | None = None,
    read_peak_container_memory_bytes: Callable[[], int | None] | None = None,
    run_sync: RunSync | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    output_drain_timeout_seconds: float = _OUTPUT_DRAIN_TIMEOUT_SECONDS,
) -> int:
    if run_sync is not None:
        run_sync.restore(run)
    if tracking_store is not None:
        checkpoint = resumable_checkpoint(run)
        resume_step = None if checkpoint is None else int(checkpoint.name)
        seed_tracking_store(run / STAGED_TRACKING_STORE, tracking_store, resume_step)
    return run_training(
        argv,
        artifacts=_FileRunArtifacts(
            run,
            trainer_output,
            run_sync,
            base_config_source=base_config_source,
            tracking_store=tracking_store,
            sync_interval_seconds=sync_interval_seconds,
            monotonic=monotonic,
        ),
        start_process=start_process,
        start_output_capture=lambda stream: _ThreadOutputCapture(
            stream,
            run / "progress.jsonl",
            TrainerProgress(log_freq, total_steps),
            drain_timeout_seconds=output_drain_timeout_seconds,
        ),
        sample_shm_used_bytes=sample_shm_used_bytes or _shm_used_bytes,
        sample_gpu_memory_used_mib=sample_gpu_memory_used_mib or nvidia_smi_memory_used_mib,
        read_peak_container_memory_bytes=read_peak_container_memory_bytes or cgroup_memory_peak_bytes,
        wait_for_next_poll=lambda: time.sleep(poll_interval_seconds),
        gpu_count=gpu_count,
        batch_size=batch_size,
    )


def _record_output(stream: object | None, progress_path: Path, tracker: TrainerProgress) -> None:
    if stream is None:
        return
    if not isinstance(stream, TextIOBase):
        raise RuntimeError("trainer stdout is not a text stream")
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    recording_failed = False
    with progress_path.open("a") as progress:
        for line in stream:
            print(line, end="", flush=True)
            try:
                event = tracker.observe(line)
                if event is not None:
                    progress.write(json.dumps(event, separators=(",", ":")) + "\n")
                    progress.flush()
            except Exception:
                # Never stop reading: the trainer blocks on its next log write once the pipe fills
                if not recording_failed:
                    _LOGGER.exception("Trainer progress not recorded to %s; still forwarding its output", progress_path)
                recording_failed = True


def start_trainer_process(argv: list[str], *, environment: Mapping[str, str]) -> TrainerProcess:
    process = subprocess.Popen(  # noqa: S603
        argv,
        env={**os.environ, **environment},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        # A stray non-UTF-8 byte must not kill the only reader of this pipe
        errors="replace",
        bufsize=1,
    )
    if process.stdout is not None and not isinstance(process.stdout, TextIOBase):
        raise RuntimeError("trainer stdout is not a text stream")
    return process


def _run_nvidia_smi(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=timeout)  # noqa: S603


def nvidia_smi_memory_used_mib(
    run: Callable[[list[str], float], subprocess.CompletedProcess[str]] = _run_nvidia_smi,
    timeout_seconds: float = _NVIDIA_SMI_TIMEOUT_SECONDS,
) -> GpuMemorySample | None:
    try:
        completed = run(_NVIDIA_SMI_MEMORY_USED, timeout_seconds)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_memory_used_mib(completed.stdout)


def cgroup_memory_peak_bytes(path: Path = _CGROUP_MEMORY_PEAK) -> int | None:
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


def _shm_used_bytes() -> int:
    stats = os.statvfs("/dev/shm")  # noqa: S108 - fixed container tmpfs is the metric target
    return (stats.f_blocks - stats.f_bfree) * stats.f_frsize


def _write_measurements(run: Path, measurements: RunMeasurements) -> None:
    checkpoints_root = run / "checkpoints"
    committed = [
        path
        for path in checkpoints_root.glob("*")
        if path.is_dir() and path.name.isdigit() and (path / CHECKPOINT_COMPLETE).is_file()
    ]
    final = max(committed, key=lambda path: int(path.name), default=None)
    final_bytes = None
    final_step = None
    if final is not None:
        final_step = int(final.name)
        final_bytes = sum(path.stat().st_size for path in final.rglob("*") if path.is_file() and not path.is_symlink())
    payload = {
        "peak_shm_used_bytes": measurements.peak_shm_used_bytes,
        "peak_gpu_memory_used_mib": measurements.peak_gpu_memory_used_mib,
        "peak_container_memory_bytes": measurements.peak_container_memory_bytes,
        "final_checkpoint_step": final_step,
        "final_checkpoint_bytes": final_bytes,
        "gpu_count": measurements.gpu_count,
        "batch_size_per_gpu": measurements.batch_size_per_gpu,
        "effective_batch_size": measurements.effective_batch_size,
    }
    (run / "measurements.json").write_text(json.dumps(payload, sort_keys=True) + "\n")


def prepare_batch_workspace(
    spec: JobSpec,
    argv: list[str],
    scratch: Path,
    resolve: Callable[[str, Path], str] = resolve_artifact,
) -> BatchWorkspace:
    staging_root = scratch / "staged"
    dataset_ref = os.environ.get("LABS_DATASET_REF", spec.dataset.uri)
    dataset = staging_root / resolve(dataset_ref, staging_root)
    base_model = None
    if spec.base_checkpoint is not None:
        base_ref = os.environ.get("LABS_BASE_MODEL_REF", spec.base_checkpoint.uri)
        base_model = staging_root / resolve(base_ref, staging_root)
    # Not pre-created: lerobot's cfg.validate() refuses a pre-existing output_dir when resume=False
    trainer_output = scratch / "output"
    spec_path = scratch / "job_spec.json"
    spec_path.write_text(spec.model_dump_json())
    replacements = {
        "/workspace/dataset": str(dataset),
        "/workspace/output": str(trainer_output),
    }
    if base_model is not None:
        replacements["/workspace/base_model"] = str(base_model)
    rewritten = list(argv)
    for index, argument in enumerate(rewritten):
        for source, destination in replacements.items():
            if source in argument:
                rewritten[index] = argument.replace(source, destination)
                break
    return BatchWorkspace(
        argv=rewritten,
        dataset=dataset,
        spec_path=spec_path,
        run=scratch / "run",
        trainer_output=trainer_output,
        staging_root=staging_root,
        base_model=base_model,
    )


def fetch_launch_document(client: LaunchObjects, ref: str, sha256: str) -> LaunchDocument:
    location = parse_ref(ref)
    bucket, _, key = location.value.partition("/")
    if location.scheme != "s3" or not bucket or not key:
        raise LaunchDocumentRefused(f"launch ref must be s3:<bucket>/<key>, got {ref!r}")
    content = client.get_object(Bucket=bucket, Key=key)["Body"].read()
    return read_launch_document(content, sha256)


def main() -> int:
    run_sync = None
    launch_ref = os.environ.get("LABS_LAUNCH_REF")
    if launch_ref is not None:
        s3 = boto3.client("s3")
        # Before staging, so a bad ref fails ahead of the dataset download
        run_sync = S3RunSync(s3, os.environ["LABS_PRIVATE_RUN_REF"])
        launch = fetch_launch_document(s3, launch_ref, os.environ["LABS_LAUNCH_SHA256"])
        # /scratch outlives a job on a reused instance; job-id namespacing scopes resume to this job's own retries
        workspace = prepare_batch_workspace(launch.spec, list(launch.argv), Path("/scratch") / launch.spec.job_id)
        job_spec = workspace.spec_path
        run = workspace.run
        trainer_output = workspace.trainer_output
        argv = workspace.argv
        dataset = workspace.dataset
        base_model = workspace.base_model
    else:
        job_spec = Path("/workspace/job_spec.json")
        run = Path("/workspace/run")
        trainer_output = Path("/workspace/output")
        argv = sys.argv[1:]
        dataset = Path("/workspace/dataset")
        base_model = Path("/workspace/base_model")
    validate_spec_version(job_spec)
    spec = JobSpec.model_validate_json(job_spec.read_text())
    # Also catches a caller's image_digest that runs another trainer than the one the manifest will record
    if (failure := trainer_version_failure(spec.trainer_version, installed_beside(argv[0]))) is not None:
        return record_launch_failure(run, failure, run_sync)
    manifest_digest = spec.dataset.manifest_digest
    if manifest_digest is not None:
        failure = dataset_integrity_failure(dataset, manifest_digest)
        if failure is not None:
            return record_launch_failure(run, failure, run_sync)
    bundled_base_config = base_config_source(spec, base_model)
    if bundled_base_config is not None and (failure := base_config_failure(bundled_base_config)) is not None:
        return record_launch_failure(run, failure, run_sync)
    # Outside output_dir: seeding may create it before a fresh start, which lerobot refuses on an existing output_dir
    tracking_store = trainer_output.parent / "trackio"
    trainer_environment = {"TRACKIO_DIR": str(tracking_store)}
    return run_container_training(
        build_trainer_command(argv, spec.resources.gpu_count),
        run=run,
        trainer_output=trainer_output,
        start_process=lambda trainer_argv: start_trainer_process(trainer_argv, environment=trainer_environment),
        base_config_source=bundled_base_config,
        tracking_store=tracking_store,
        gpu_count=spec.resources.gpu_count,
        batch_size=spec.hyperparams.batch_size,
        log_freq=spec.hyperparams.log_freq,
        total_steps=spec.hyperparams.steps,
        run_sync=run_sync,
    )

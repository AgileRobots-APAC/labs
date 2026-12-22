from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pipeline_artifacts import resolve_artifact
from pipeline_artifacts.refs import parse_ref

from training.adapters.atomic_file import replace_bytes
from training.adapters.commands import CommandRunner
from training.adapters.local_paths import is_loadable_checkpoint, parse_local_uri
from training.application.errors import NotSubmitted, PreflightError
from training.application.progress import latest_progress, progress_events
from training.domain.models import (
    BackendJobState,
    JobSpec,
    JobState,
    LogPage,
)

_OOM_SCORE_MIN = -1000
_OOM_SCORE_MAX = 1000


@dataclass(frozen=True)
class DockerContainerState:
    running: bool
    exit_code: int | None
    # set when the kernel OOM-killed any process in the container's cgroup, not only its PID 1
    oom_killed: bool = False


def parse_container_state(inspect_state_json: str) -> DockerContainerState:
    """Map `docker inspect --format '{{json .State}}'` output onto a container state."""
    state = json.loads(inspect_state_json)
    return DockerContainerState(
        running=bool(state["Running"]),
        exit_code=None if state["Running"] else state["ExitCode"],
        oom_killed=bool(state.get("OOMKilled", False)),
    )


class DockerEngine(Protocol):
    def run(self, argv: list[str]) -> str: ...

    # None only when no such container exists; any other docker failure raises
    def inspect(self, name: str) -> DockerContainerState | None: ...

    def kill(self, name: str) -> None: ...

    def logs(self, name: str) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class LocalDockerConfig:
    datasets_root: Path
    artifacts_root: Path
    oom_score_adj: int
    gpu_device_ids: tuple[str, ...] | None = None
    forward_hf_token: bool = False
    disable_nccl_p2p: bool = False

    def __post_init__(self) -> None:
        if not _OOM_SCORE_MIN <= self.oom_score_adj <= _OOM_SCORE_MAX:
            raise ValueError("oom_score_adj must be between -1000 and 1000")
        if self.gpu_device_ids is not None and (
            not self.gpu_device_ids or any(not device_id for device_id in self.gpu_device_ids)
        ):
            raise ValueError("gpu_device_ids must contain non-empty device IDs")
        if self.gpu_device_ids is not None and len(set(self.gpu_device_ids)) != len(self.gpu_device_ids):
            raise ValueError("gpu_device_ids must be unique")


class LocalDockerBackend:
    name = "local"
    enforces_runtime_timeout = False

    def __init__(
        self,
        engine: DockerEngine,
        config: LocalDockerConfig,
        artifact_resolver: Callable[[str, Path], str] = resolve_artifact,
    ) -> None:
        self._engine = engine
        self._config = config
        self._artifact_resolver = artifact_resolver

    def check_submittable(self, spec: JobSpec) -> None:
        pass

    def submit(self, spec: JobSpec, argv: list[str]) -> str:
        try:
            command = self._run_command(spec, argv)
        except Exception as error:
            raise NotSubmitted(f"local Docker job not submitted: {error}") from error
        try:
            self._engine.run(command)
        except Exception as error:
            # `docker run` can create the container and then fail to start it: the reconciler adopts that one
            if self._engine.inspect(spec.job_id) is not None:
                raise
            raise NotSubmitted(f"local Docker job not submitted: {error}") from error
        return spec.job_id

    def _run_command(self, spec: JobSpec, argv: list[str]) -> list[str]:
        dataset = self._dataset_path(spec)
        base_checkpoint = self._base_checkpoint_path(spec)
        if self._config.gpu_device_ids is not None and len(self._config.gpu_device_ids) != spec.resources.gpu_count:
            raise ValueError("configured GPU device count must match resources.gpu_count")
        gpu_request = (
            str(spec.resources.gpu_count)
            if self._config.gpu_device_ids is None
            else self._explicit_gpu_request(self._config.gpu_device_ids)
        )
        run = self._run(spec.job_id)
        run.mkdir(parents=True, exist_ok=True)
        job_spec = run / "job_spec.json"
        replace_bytes(job_spec, spec.model_dump_json().encode() + b"\n")
        command = [
            "docker",
            "run",
            "--detach",
            "--name",
            spec.job_id,
            "--gpus",
            gpu_request,
            "--memory",
            f"{spec.resources.memory_mib}m",
            "--memory-swap",
            f"{spec.resources.memory_mib}m",
            "--cpus",
            str(spec.resources.vcpu),
            "--oom-score-adj",
            str(self._config.oom_score_adj),
            # A tmpfs charged to the memory cgroup: at the job's limit it caps nothing --memory doesn't already
            f"--shm-size={spec.resources.memory_mib}m",
            "--label",
            f"labs.training.job_id={spec.job_id}",
        ]
        if self._config.forward_hf_token:
            command.extend(("--env", "HF_TOKEN"))
        if self._config.disable_nccl_p2p and spec.resources.gpu_count > 1:
            command.extend(("--env", "NCCL_P2P_DISABLE=1"))
        command.extend(
            [
                "--mount",
                f"type=bind,source={dataset},target=/workspace/dataset,readonly",
                "--mount",
                f"type=bind,source={base_checkpoint},target=/workspace/base_model,readonly",
                "--mount",
                f"type=bind,source={run},target=/workspace/run",
                "--mount",
                f"type=bind,source={job_spec},target=/workspace/job_spec.json,readonly",
                spec.image_digest,
                *argv,
            ]
        )
        return command

    @staticmethod
    def _explicit_gpu_request(device_ids: tuple[str, ...]) -> str:
        request = f"device={','.join(device_ids)}"
        return f'"{request}"' if len(device_ids) > 1 else request

    def poll(self, handle: str) -> BackendJobState:
        state = self._engine.inspect(handle)
        if state is None:
            return BackendJobState(state=JobState.UNKNOWN, reason="Docker container not found")
        progress_path = self._run(handle) / "progress.jsonl"
        lines = progress_path.read_text().splitlines() if progress_path.is_file() else []
        progress = latest_progress(progress_events(lines))
        if state.running:
            return BackendJobState(state=JobState.RUNNING, progress=progress)
        if state.exit_code == 0:
            return BackendJobState(state=JobState.SUCCEEDED, progress=progress)
        reason = f"container exited {state.exit_code}"
        if state.oom_killed:
            reason += (
                "; out of memory: the kernel killed a process at the container memory limit; "
                "raise the job's memory_mib, up to the station's limit, or lower num_workers"
            )
        return BackendJobState(state=JobState.FAILED, reason=reason, progress=progress)

    def cancel(self, handle: str, reason: str) -> None:
        state = self._engine.inspect(handle)
        # docker kill refuses a stopped container, and cancel is repeated once a race resolves
        if state is not None and state.running:
            self._engine.kill(handle)

    def logs(self, handle: str, cursor: str | None) -> LogPage:
        lines = self._engine.logs(handle)
        offset = int(cursor) if cursor is not None else 0
        return LogPage(lines=lines[offset:], next_cursor=str(max(offset, len(lines))))

    def find_by_job_id(self, job_id: str) -> str | None:
        return job_id if self._engine.inspect(job_id) is not None else None

    def _dataset_path(self, spec: JobSpec) -> Path:
        if parse_ref(spec.dataset.uri).scheme != "local":
            # under the writable artifacts root: the deployment mounts the datasets root read-only
            root = self._config.artifacts_root / ".training" / "datasets"
            staged_relative = self._artifact_resolver(spec.dataset.uri, root)
            path = root / staged_relative
            if not path.is_dir():
                raise FileNotFoundError(path)
            return path.resolve()
        try:
            relative = parse_local_uri(spec.dataset.uri)
        except ValueError as error:
            raise ValueError(f"local Docker cannot mount dataset {spec.dataset.uri!r}") from error

        path = self._config.datasets_root / relative
        if not path.is_dir():
            raise FileNotFoundError(path)
        return path.resolve()

    def _run(self, job_id: str) -> Path:
        return self._config.artifacts_root / ".training" / "runs" / job_id

    def _base_checkpoint_path(self, spec: JobSpec) -> Path:
        if spec.base_checkpoint is None:
            raise ValueError(f"recipe {spec.recipe_id} requires a resolved base checkpoint")
        if parse_ref(spec.base_checkpoint.uri).scheme != "local":
            root = self._config.artifacts_root / spec.recipe_id
            staged_relative = self._artifact_resolver(spec.base_checkpoint.uri, root)
            path = root / staged_relative
            if not is_loadable_checkpoint(path):
                raise FileNotFoundError(f"base checkpoint is not staged or published: {path}")
            return path.resolve()
        try:
            relative = parse_local_uri(spec.base_checkpoint.uri)
        except ValueError as error:
            raise ValueError(f"local Docker cannot mount base checkpoint {spec.base_checkpoint.uri!r}") from error

        path = self._config.artifacts_root / spec.recipe_id / relative
        if not is_loadable_checkpoint(path):
            raise FileNotFoundError(f"base checkpoint is not staged or published: {path}")
        return path.resolve()


class LocalImagePinner:
    """Resolves a tag to the local image ID, which also proves the image exists before a job is created"""

    def __init__(self, runner: CommandRunner) -> None:
        self._runner = runner

    def pin(self, image: str) -> str:
        result = self._runner.run(["docker", "image", "inspect", "--format", "{{.Id}}", "--", image])
        image_id = result.stdout.strip()
        if result.returncode != 0 or not image_id.startswith("sha256:"):
            raise PreflightError(
                f"trainer image {image} is not on this station ({result.stderr.strip() or image_id}): "
                "build it with `task build-training-image`"
            )
        return image_id


class CliDockerEngine:
    # Bounded so a hung dockerd cannot pile up a docker process per reconciler tick or block API workers
    def __init__(self, timeout_seconds: float = 60) -> None:
        executable = shutil.which("docker")
        if executable is None:
            raise RuntimeError("docker executable not found")
        self._executable = executable
        self._timeout_seconds = timeout_seconds

    def run(self, argv: list[str]) -> str:
        completed = subprocess.run(  # noqa: S603
            [self._executable, *argv[1:]], check=True, capture_output=True, text=True, timeout=self._timeout_seconds
        )
        return completed.stdout.strip()

    def inspect(self, name: str) -> DockerContainerState | None:
        completed = subprocess.run(  # noqa: S603
            [self._executable, "container", "inspect", "--format", "{{json .State}}", name],
            capture_output=True,
            text=True,
            check=False,
            timeout=self._timeout_seconds,
        )
        if completed.returncode == 0:
            return parse_container_state(completed.stdout)
        if "no such container" in completed.stderr.lower():
            return None
        raise RuntimeError(f"docker container inspect {name} failed: {completed.stderr.strip()}")

    def kill(self, name: str) -> None:
        subprocess.run(  # noqa: S603
            [self._executable, "kill", name], check=True, capture_output=True, timeout=self._timeout_seconds
        )

    def logs(self, name: str) -> tuple[str, ...]:
        # docker replays a container's stderr on stderr: a crash before the trainer starts (a spec the image
        # rejects, an import error) only writes there, so merge it into stdout or the job page shows no logs
        completed = subprocess.run(  # noqa: S603
            [self._executable, "logs", name],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=self._timeout_seconds,
        )
        return tuple(completed.stdout.splitlines())

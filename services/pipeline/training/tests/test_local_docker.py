from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from lerobot_fixture import HYPERPARAMS

from training.adapters import local_docker
from training.adapters.commands import CommandResult
from training.adapters.local_docker import (
    CliDockerEngine,
    DockerContainerState,
    LocalDockerBackend,
    LocalDockerConfig,
    LocalImagePinner,
    parse_container_state,
)
from training.application.errors import NotSubmitted, PreflightError
from training.domain.models import CheckpointRef, ComputeResources, JobSpec, JobState, LogPage


@dataclass
class FakeDockerEngine:
    run_calls: list[tuple[str, ...]] = field(default_factory=list)
    states: dict[str, DockerContainerState] = field(default_factory=dict)
    killed: list[str] = field(default_factory=list)

    def run(self, argv: list[str]) -> str:
        self.run_calls.append(tuple(argv))
        return "container-id"

    def inspect(self, name: str) -> DockerContainerState | None:
        return self.states.get(name)

    def kill(self, name: str) -> None:
        self.killed.append(name)

    def logs(self, name: str) -> tuple[str, ...]:
        return ("trainer output",)


def make_spec(dataset_uri: str = "local:test-dataset", tracking: dict[str, object] | None = None) -> JobSpec:
    return JobSpec.model_validate(
        {
            "tracking": tracking,
            "job_id": "job-01k4x4jj6f6n1w40e3y4gg7v9d",
            "recipe_id": "gr00t",
            "backend": "local",
            "dataset": {"type": "stored", "uri": dataset_uri, "manifest_digest": "sha256:" + "d" * 64},
            "policy_interface_digest": "sha256:" + "e" * 64,
            "base_checkpoint": {"uri": "local:base-models/gr00t-n1.7-3b"},
            "output": {"uri": "local:final"},
            "hyperparams": HYPERPARAMS,
            "contract": {
                "content": {},
                "digest": "sha256:44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
            },
            "image_digest": "sha256:gr00t",
            "trainer_version": "lerobot==0.7.0",
        }
    )


def make_backend(
    tmp_path: Path,
    engine: FakeDockerEngine,
    gpu_device_ids: tuple[str, ...] | None = None,
    forward_hf_token: bool = False,
    disable_nccl_p2p: bool = False,
) -> LocalDockerBackend:
    datasets = tmp_path / "datasets"
    (datasets / "test-dataset").mkdir(parents=True)
    base_checkpoint = tmp_path / "artifacts" / "gr00t" / "base-models" / "gr00t-n1.7-3b"
    base_checkpoint.mkdir(parents=True)
    (base_checkpoint / ".publication_complete").touch()
    return LocalDockerBackend(
        engine,
        LocalDockerConfig(
            datasets_root=datasets,
            artifacts_root=tmp_path / "artifacts",
            oom_score_adj=500,
            gpu_device_ids=gpu_device_ids,
            forward_hf_token=forward_hf_token,
            disable_nccl_p2p=disable_nccl_p2p,
        ),
    )


def test_submit_rejects_private_checkpoint_marker_as_published_base(tmp_path) -> None:
    engine = FakeDockerEngine()
    backend = make_backend(tmp_path, engine)
    base_checkpoint = tmp_path / "artifacts" / "gr00t" / "base-models" / "gr00t-n1.7-3b"
    (base_checkpoint / ".publication_complete").unlink()
    (base_checkpoint / ".checkpoint_complete").touch()

    with pytest.raises(NotSubmitted, match="base checkpoint is not staged or published"):
        backend.submit(make_spec(), ["lerobot-train"])


def test_submit_accepts_staged_stock_base(tmp_path) -> None:
    engine = FakeDockerEngine()
    backend = make_backend(tmp_path, engine)
    base_checkpoint = tmp_path / "artifacts" / "gr00t" / "base-models" / "gr00t-n1.7-3b"
    (base_checkpoint / ".publication_complete").unlink()
    (base_checkpoint / ".stage_complete").touch()

    backend.submit(make_spec(), ["lerobot-train"])

    assert len(engine.run_calls) == 1


def test_submit_bounds_the_container_and_its_shared_memory_by_the_job_and_mounts_the_dataset_read_only(
    tmp_path,
) -> None:
    engine = FakeDockerEngine()
    backend = make_backend(tmp_path, engine)
    spec = make_spec().model_copy(update={"resources": ComputeResources(gpu_count=1, vcpu=24, memory_mib=100000)})

    handle = backend.submit(spec, ["lerobot-train", "--steps=20"])

    assert handle == spec.job_id
    [command] = engine.run_calls
    assert command[:16] == (
        "docker",
        "run",
        "--detach",
        "--name",
        spec.job_id,
        "--gpus",
        "1",
        "--memory",
        "100000m",
        "--memory-swap",
        "100000m",
        "--cpus",
        "24",
        "--oom-score-adj",
        "500",
        "--shm-size=100000m",
    )
    assert "--rm" not in command
    label_index = command.index("--label")
    assert command[label_index + 1] == f"labs.training.job_id={spec.job_id}"
    assert any(value.endswith("target=/workspace/dataset,readonly") for value in command)
    assert any(value.endswith("target=/workspace/base_model,readonly") for value in command)
    assert command[-3:] == ("sha256:gr00t", "lerobot-train", "--steps=20")
    job_spec = tmp_path / "artifacts" / ".training" / "runs" / spec.job_id / "job_spec.json"
    assert job_spec.is_file()
    assert job_spec.read_text().endswith("\n")


def test_submit_allocates_requested_gpu_count(tmp_path) -> None:
    engine = FakeDockerEngine()
    backend = make_backend(tmp_path, engine)
    raw_spec = make_spec().model_dump(mode="python") | {"resources": {"gpu_count": 4}}

    backend.submit(JobSpec.model_validate(raw_spec), ["lerobot-train"])

    [command] = engine.run_calls
    assert command[command.index("--gpus") + 1] == "4"


def test_submit_allocates_explicit_gpu_devices(tmp_path) -> None:
    engine = FakeDockerEngine()
    backend = make_backend(tmp_path, engine, gpu_device_ids=("1",))

    backend.submit(make_spec(), ["lerobot-train"])

    [command] = engine.run_calls
    assert command[command.index("--gpus") + 1] == "device=1"


def test_submit_quotes_multiple_explicit_gpu_devices(tmp_path) -> None:
    engine = FakeDockerEngine()
    backend = make_backend(tmp_path, engine, gpu_device_ids=("0", "1"))
    raw_spec = make_spec().model_dump(mode="python") | {"resources": {"gpu_count": 2}}

    backend.submit(JobSpec.model_validate(raw_spec), ["lerobot-train"])

    [command] = engine.run_calls
    assert command[command.index("--gpus") + 1] == '"device=0,1"'


def test_submit_forwards_hugging_face_token_by_name(tmp_path) -> None:
    engine = FakeDockerEngine()
    backend = make_backend(tmp_path, engine, forward_hf_token=True)

    backend.submit(make_spec(), ["lerobot-train"])

    [command] = engine.run_calls
    assert command[command.index("--env") + 1] == "HF_TOKEN"


def test_a_tracked_job_gets_no_trackio_env_so_it_logs_only_to_its_local_store(tmp_path) -> None:
    engine = FakeDockerEngine()

    make_backend(tmp_path, engine).submit(make_spec(tracking={"project": "labs", "run_name": "gr00t-job-1"}), ["train"])

    [command] = engine.run_calls
    environment = [command[index + 1] for index, argument in enumerate(command) if argument == "--env"]
    assert not [name for name in environment if name.startswith("TRACKIO_")]


def test_submit_disables_nccl_p2p_only_for_multiple_gpus(tmp_path) -> None:
    engine = FakeDockerEngine()
    backend = make_backend(tmp_path, engine, gpu_device_ids=("0", "1"), disable_nccl_p2p=True)
    raw_spec = make_spec().model_dump(mode="python") | {"resources": {"gpu_count": 2}}

    backend.submit(JobSpec.model_validate(raw_spec), ["lerobot-train"])

    [command] = engine.run_calls
    env_values = [command[index + 1] for index, value in enumerate(command) if value == "--env"]
    assert "NCCL_P2P_DISABLE=1" in env_values


def test_submit_rejects_gpu_device_count_mismatch(tmp_path) -> None:
    engine = FakeDockerEngine()
    backend = make_backend(tmp_path, engine, gpu_device_ids=("1",))
    raw_spec = make_spec().model_dump(mode="python") | {"resources": {"gpu_count": 2}}

    with pytest.raises(NotSubmitted, match="configured GPU device count must match"):
        backend.submit(JobSpec.model_validate(raw_spec), ["lerobot-train"])


class FailingRunEngine(FakeDockerEngine):
    def run(self, argv: list[str]) -> str:
        raise RuntimeError("docker run failed")


def test_a_failed_docker_run_that_created_no_container_is_not_submitted(tmp_path) -> None:
    backend = make_backend(tmp_path, FailingRunEngine())

    with pytest.raises(NotSubmitted, match="docker run failed"):
        backend.submit(make_spec(), ["lerobot-train"])


def test_a_failed_docker_run_that_left_a_container_stays_adoptable(tmp_path) -> None:
    spec = make_spec()
    engine = FailingRunEngine(states={spec.job_id: DockerContainerState(running=False, exit_code=125)})

    with pytest.raises(RuntimeError, match="docker run failed"):
        make_backend(tmp_path, engine).submit(spec, ["lerobot-train"])


def test_logs_resume_after_the_last_line_and_hand_back_the_same_cursor_once_drained(tmp_path) -> None:
    backend = make_backend(tmp_path, FakeDockerEngine())

    first = backend.logs("job", None)

    assert first == LogPage(lines=("trainer output",), next_cursor="1")
    assert backend.logs("job", first.next_cursor) == LogPage(lines=(), next_cursor="1")


def test_submit_materializes_s3_inputs_before_read_only_mounts(tmp_path) -> None:
    engine = FakeDockerEngine()
    resolved: list[tuple[str, Path]] = []

    def resolve(ref: str, root: Path) -> str:
        resolved.append((ref, root))
        relative = "staged-dataset" if "dataset" in ref else "staged-base"
        target = root / relative
        target.mkdir(parents=True)
        (target / ".stage_complete").touch()
        return relative

    datasets = tmp_path / "datasets"
    artifacts = tmp_path / "artifacts"
    backend = LocalDockerBackend(
        engine,
        LocalDockerConfig(
            datasets_root=datasets,
            artifacts_root=artifacts,
            oom_score_adj=500,
        ),
        artifact_resolver=resolve,
    )
    spec = make_spec("s3:bucket/dataset").model_copy(
        update={
            "base_checkpoint": CheckpointRef(uri="s3:bucket/base"),
            "output": CheckpointRef(uri="s3:bucket/output"),
        }
    )

    backend.submit(JobSpec.model_validate(spec.model_dump()), ["lerobot-train"])

    assert resolved == [
        # the deployment mounts the datasets root read-only
        ("s3:bucket/dataset", artifacts / ".training" / "datasets"),
        ("s3:bucket/base", artifacts / "gr00t"),
    ]
    [command] = engine.run_calls
    assert any(f"source={artifacts / '.training/datasets/staged-dataset'}" in value for value in command)
    assert any(f"source={artifacts / 'gr00t/staged-base'}" in value for value in command)


def test_poll_reads_latest_valid_progress_without_failing_on_bad_lines(tmp_path) -> None:
    engine = FakeDockerEngine()
    backend = make_backend(tmp_path, engine)
    spec = make_spec()
    backend.submit(spec, ["lerobot-train"])
    progress_path = tmp_path / "artifacts" / ".training" / "runs" / spec.job_id / "progress.jsonl"
    progress_path.write_text('bad line\n{"event":"step","step":4,"total":20,"loss":0.5}\n')
    engine.states[spec.job_id] = DockerContainerState(running=True, exit_code=None)

    state = backend.poll(spec.job_id)

    assert state.state is JobState.RUNNING
    assert state.progress is not None and state.progress.current == 4


def test_poll_maps_exit_and_recovers_by_job_name(tmp_path) -> None:
    engine = FakeDockerEngine(states={"job-known": DockerContainerState(running=False, exit_code=0)})
    backend = make_backend(tmp_path, engine)

    assert backend.find_by_job_id("job-known") == "job-known"
    assert backend.find_by_job_id("job-missing") is None
    assert backend.poll("job-known").state is JobState.SUCCEEDED


def test_cancel_kills_only_a_running_container(tmp_path) -> None:
    engine = FakeDockerEngine(
        states={
            "job-running": DockerContainerState(running=True, exit_code=None),
            "job-exited": DockerContainerState(running=False, exit_code=137),
        }
    )
    backend = make_backend(tmp_path, engine)

    for handle in ("job-running", "job-exited", "job-missing"):
        backend.cancel(handle, "cancelled: requested by an operator")

    assert engine.killed == ["job-running"]


def test_poll_names_an_oom_kill_in_the_failure_reason(tmp_path) -> None:
    engine = FakeDockerEngine(
        states={
            "job-oom": DockerContainerState(running=False, exit_code=1, oom_killed=True),
            "job-crash": DockerContainerState(running=False, exit_code=1),
        }
    )
    backend = make_backend(tmp_path, engine)

    oom = backend.poll("job-oom")
    assert oom.state is JobState.FAILED
    assert oom.reason == (
        "container exited 1; out of memory: the kernel killed a process at the container memory limit; "
        "raise the job's memory_mib, up to the station's limit, or lower num_workers"
    )
    assert backend.poll("job-crash").reason == "container exited 1"


def test_container_state_reads_docker_inspect_running_exit_code_and_oom_kill() -> None:
    assert parse_container_state('{"Running": true, "ExitCode": 0, "OOMKilled": false}') == DockerContainerState(
        running=True, exit_code=None
    )
    assert parse_container_state('{"Running": false, "ExitCode": 137, "OOMKilled": true}') == DockerContainerState(
        running=False, exit_code=137, oom_killed=True
    )
    assert parse_container_state('{"Running": false, "ExitCode": 1}') == DockerContainerState(
        running=False, exit_code=1
    )


class InspectRunner:
    def __init__(self, result: CommandResult) -> None:
        self.result = result
        self.argv: list[str] = []

    def run(self, argv: list[str]) -> CommandResult:
        self.argv = argv
        return self.result


def test_image_pinner_records_the_local_image_id_for_a_tag() -> None:
    runner = InspectRunner(CommandResult(0, "sha256:" + "a" * 64 + "\n", ""))

    assert LocalImagePinner(runner).pin("labs-lerobot-train:local") == "sha256:" + "a" * 64
    assert runner.argv == ["docker", "image", "inspect", "--format", "{{.Id}}", "--", "labs-lerobot-train:local"]


def test_image_pinner_never_reads_an_image_name_as_a_docker_option() -> None:
    runner = InspectRunner(CommandResult(1, "", "Error: No such image: --help\n"))

    with pytest.raises(PreflightError):
        LocalImagePinner(runner).pin("--help")
    assert runner.argv[-2:] == ["--", "--help"]


def test_image_pinner_rejects_an_image_missing_from_the_station() -> None:
    runner = InspectRunner(CommandResult(1, "", "Error: No such image: labs-lerobot-train:local\n"))

    with pytest.raises(PreflightError, match=r"No such image.*task build-training-image"):
        LocalImagePinner(runner).pin("labs-lerobot-train:local")


def _cli_engine(monkeypatch, outcome: subprocess.CompletedProcess[str] | Exception) -> tuple[CliDockerEngine, list]:
    calls: list[tuple[list[str], dict[str, object]]] = []

    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((argv, kwargs))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(local_docker.shutil, "which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(local_docker.subprocess, "run", run)
    return CliDockerEngine(timeout_seconds=7), calls


def test_cli_inspect_reads_only_containers_and_reports_a_missing_one_as_none(monkeypatch) -> None:
    missing = subprocess.CompletedProcess([], 1, "", "Error response from daemon: No such container: job-x\n")
    engine, calls = _cli_engine(monkeypatch, missing)

    assert engine.inspect("job-x") is None
    [(argv, kwargs)] = calls
    assert argv[1:3] == ["container", "inspect"]
    assert kwargs["timeout"] == 7


def test_cli_inspect_raises_when_docker_fails_for_any_other_reason(monkeypatch) -> None:
    daemon_down = subprocess.CompletedProcess([], 1, "", "Cannot connect to the Docker daemon\n")
    engine, _ = _cli_engine(monkeypatch, daemon_down)

    with pytest.raises(RuntimeError, match="Cannot connect to the Docker daemon"):
        engine.inspect("job-x")


@pytest.mark.parametrize(
    "call",
    [
        lambda engine: engine.run(["docker", "run", "image"]),
        lambda engine: engine.inspect("job-x"),
        lambda engine: engine.kill("job-x"),
        lambda engine: engine.logs("job-x"),
    ],
    ids=["run", "inspect", "kill", "logs"],
)
def test_every_cli_call_is_bounded_by_the_timeout(monkeypatch, call) -> None:
    engine, calls = _cli_engine(monkeypatch, subprocess.TimeoutExpired(["docker"], 7))

    with pytest.raises(subprocess.TimeoutExpired):
        call(engine)

    assert calls[0][1]["timeout"] == 7

from __future__ import annotations

import json

import httpx
import pytest

from training.application.doctor import ProbeResult, RootProbe
from training.cli import (
    TrainingClient,
    build_parser,
    execute,
    follow_logs,
    format_doctor,
    format_progress_csv,
    format_record,
    run_local_doctor,
    watch_job,
)
from training.cli.client import TrainingApiError


def test_training_client_uses_only_http_api() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    http_client = httpx.Client(transport=httpx.MockTransport(respond), base_url="http://training:3003")
    client = TrainingClient(http_client)

    assert client.submit({"recipe_id": "gr00t"}) == {"ok": True}
    client.list_jobs(state="RUNNING", recipe="gr00t", backend="local")
    client.logs("job-abc", cursor="2")
    client.cancel("job-abc")
    client.list_models()
    client.model_status("gr00t")
    client.stage_model("gr00t")
    client.health()

    assert [(request.method, request.url.path) for request in requests] == [
        ("POST", "/training/jobs"),
        ("GET", "/training/jobs"),
        ("GET", "/training/jobs/job-abc/logs"),
        ("POST", "/training/jobs/job-abc/cancel"),
        ("GET", "/training/models"),
        ("GET", "/training/models/gr00t"),
        ("POST", "/training/models/gr00t/stage"),
        ("GET", "/health"),
    ]
    assert dict(requests[1].url.params) == {"state": "RUNNING", "recipe": "gr00t", "backend": "local"}
    assert dict(requests[2].url.params) == {"cursor": "2"}


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (
            httpx.Response(422, json={"code": "preflight_failed", "detail": "dataset contract is missing"}),
            "preflight_failed: dataset contract is missing",
        ),
        (httpx.Response(502, text="upstream unavailable"), "HTTP 502 Bad Gateway: upstream unavailable"),
    ],
)
def test_training_client_reports_readable_api_errors(response: httpx.Response, message: str) -> None:
    client = TrainingClient(httpx.Client(transport=httpx.MockTransport(lambda _: response), base_url="http://training"))

    with pytest.raises(TrainingApiError, match=message):
        client.submit_local({"recipe_id": "gr00t"})


class FakePollingClient:
    def __init__(self) -> None:
        self.states = iter(
            [
                {"state": "SUBMITTED", "spec": {"job_id": "job-abc"}},
                {"state": "RUNNING", "spec": {"job_id": "job-abc"}},
                {"state": "SUCCEEDED", "spec": {"job_id": "job-abc"}},
            ]
        )
        self.log_calls: list[str | None] = []

    def get_job(self, _job_id: str) -> dict[str, object]:
        return next(self.states)

    def logs(self, _job_id: str, cursor: str | None = None) -> dict[str, object]:
        self.log_calls.append(cursor)
        return {"lines": [], "next_cursor": cursor}


class FakeDoctorEnvironment:
    def __init__(self) -> None:
        self.roots: list[str] = []

    def docker_access(self) -> ProbeResult:
        return ProbeResult(ok=True)

    def gpu_consumers(self) -> ProbeResult:
        return ProbeResult(ok=True)

    def training_containers(self) -> ProbeResult:
        return ProbeResult(ok=True)

    def host_memory_mib(self) -> int | None:
        return None

    def root(self, path: str) -> RootProbe:
        self.roots.append(path)
        return RootProbe(path=path, exists=True, readable=True, writable=True)


def test_watch_stops_after_terminal_state() -> None:
    client = FakePollingClient()
    sleeps: list[float] = []

    records = list(watch_job(client, "job-abc", 0.25, sleeps.append))

    assert [record["state"] for record in records] == ["SUBMITTED", "RUNNING", "SUCCEEDED"]
    assert sleeps == [0.25, 0.25]


def test_follow_logs_drains_continuation_pages_after_job_is_terminal() -> None:
    class TerminalPagedClient:
        def __init__(self) -> None:
            self.log_calls: list[str | None] = []

        def get_job(self, _job_id: str) -> dict[str, object]:
            return {"state": "SUCCEEDED", "spec": {"job_id": "job-abc"}}

        def logs(self, _job_id: str, cursor: str | None = None) -> dict[str, object]:
            self.log_calls.append(cursor)
            pages = {
                None: {"lines": ["first"], "next_cursor": "page-2"},
                "page-2": {"lines": ["second"], "next_cursor": None},
            }
            return pages[cursor]

    client = TerminalPagedClient()

    lines = list(follow_logs(client, "job-abc", None, 0.25, lambda _: None))

    assert lines == ["first", "second"]
    assert client.log_calls == [None, "page-2"]


class PagedClient:
    """Serves its pages in order and records the cursor each was asked with."""

    def __init__(self, states: list[str], pages: list[dict[str, object]]) -> None:
        self._states = iter(states)
        self._pages = iter(pages)
        self.log_calls: list[str | None] = []

    def get_job(self, _job_id: str) -> dict[str, object]:
        return {"state": next(self._states), "spec": {"job_id": "job-abc"}}

    def logs(self, _job_id: str, cursor: str | None = None) -> dict[str, object]:
        self.log_calls.append(cursor)
        return next(self._pages)


def test_follow_logs_resumes_from_the_backend_cursor_and_waits_while_it_repeats() -> None:
    client = PagedClient(
        ["RUNNING", "RUNNING", "SUCCEEDED"],
        [
            {"lines": ["first"], "next_cursor": "token-1"},
            {"lines": [], "next_cursor": "token-1"},
            {"lines": [], "next_cursor": "token-1"},
        ],
    )
    sleeps: list[float] = []

    lines = list(follow_logs(client, "job-abc", None, 0.25, sleeps.append))

    assert lines == ["first"]
    assert client.log_calls == [None, "token-1", "token-1"]
    assert sleeps == [0.25]


def test_follow_logs_keeps_its_cursor_while_the_backend_has_no_log_yet() -> None:
    client = PagedClient(
        ["SUBMITTED", "RUNNING", "SUCCEEDED"],
        [
            {"lines": [], "next_cursor": None},
            {"lines": ["first"], "next_cursor": "token-1"},
            {"lines": [], "next_cursor": "token-1"},
        ],
    )

    lines = list(follow_logs(client, "job-abc", None, 0.25, lambda _: None))

    assert lines == ["first"]
    assert client.log_calls == [None, None, "token-1"]


def test_parser_exposes_poc_commands_and_output_modes() -> None:
    parser = build_parser()

    submit = parser.parse_args(["submit-local", "request.json", "--dry-run", "--json"])
    get = parser.parse_args(["get", "job-abc", "--json"])
    watch = parser.parse_args(["watch", "job-abc", "--interval", "0.5"])
    logs = parser.parse_args(["logs", "job-abc", "--follow", "--interval", "0.25"])
    doctor = parser.parse_args(["doctor", "--local", "--json"])
    service_doctor = parser.parse_args(["doctor", "--service"])

    assert (submit.command, submit.dry_run, submit.json) == ("submit-local", True, True)
    assert (get.command, get.json) == ("get", True)
    assert (watch.command, watch.interval) == ("watch", 0.5)
    assert (logs.follow, logs.interval) == (True, 0.25)
    assert (doctor.local, doctor.json) == (True, True)
    assert (service_doctor.local, service_doctor.service) == (False, True)
    with pytest.raises(SystemExit):
        parser.parse_args(["doctor"])
    with pytest.raises(SystemExit):
        parser.parse_args(["doctor", "--local", "--service"])


def test_concise_formatters_preserve_operational_evidence() -> None:
    record = {
        "state": "RUNNING",
        "reason": "loading dataset",
        "progress": {"current": 20, "total": 100},
        "spec": {"job_id": "job-abc", "recipe_id": "gr00t", "backend": "local"},
    }
    report = {
        "advisory_only": True,
        "checks": [
            {"name": "docker_access", "status": "PASS", "evidence": ["28.3.3"]},
            {"name": "gpu_consumers", "status": "WARN", "evidence": ["GPU 0 pid=42"]},
        ],
    }

    assert format_record(record) == "job-abc RUNNING gr00t/local step=20/100 reason=loading dataset"
    assert format_doctor(report) == [
        "PASS docker_access: 28.3.3",
        "WARN gpu_consumers: GPU 0 pid=42",
        "ADVISORY only; this does not reserve the station",
    ]


def test_record_summary_shows_the_latest_losses() -> None:
    record = {
        "state": "RUNNING",
        "progress": {"current": 400, "total": 1000, "message": "loss=0.25 lr=0.0001 eval_loss=0.61"},
        "spec": {"job_id": "job-abc", "recipe_id": "gr00t", "backend": "local"},
    }

    assert format_record(record) == "job-abc RUNNING gr00t/local step=400/1000 loss=0.25 lr=0.0001 eval_loss=0.61"


def test_record_summary_flags_stale_records_and_shows_publication_progress_without_a_step() -> None:
    stale = {
        "state": "RUNNING",
        "stale": True,
        "updated_at": "2026-09-23T09:00:00Z",
        "spec": {"job_id": "job-abc", "recipe_id": "gr00t", "backend": "aws_batch"},
    }
    publishing = {
        "state": "PUBLISHING",
        "progress": {
            "current": 12_300_000_000,
            "total": 25_500_000_000,
            "message": "publishing checkpoint 30000: 12.3/25.5 GB",
        },
        "spec": {"job_id": "job-abc", "recipe_id": "gr00t", "backend": "aws_batch"},
    }

    assert format_record(stale) == "job-abc RUNNING gr00t/aws_batch STALE since 2026-09-23T09:00:00Z"
    assert format_record(publishing) == "job-abc PUBLISHING gr00t/aws_batch publishing checkpoint 30000: 12.3/25.5 GB"


def test_service_doctor_reads_the_control_plane_health(capsys) -> None:
    class HealthClient:
        def health(self) -> dict[str, object]:
            return {
                "status": "degraded",
                "reasons": ["AWS credentials failed: token expired"],
                "credentials": {
                    "ok": False,
                    "source": "static",
                    "expires_at": "2026-09-23T09:00:00Z",
                    "error": "token expired",
                    "checked_at": "2026-09-23T12:00:00Z",
                },
                "stale_jobs": [],
            }

    execute(build_parser().parse_args(["doctor", "--service"]), client=HealthClient(), environ={})

    assert capsys.readouterr().out.splitlines() == [
        "FAIL aws_credentials: source=static; expires_at=2026-09-23T09:00:00+00:00; error=token expired",
        "PASS stale_jobs: none observed",
    ]


def test_progress_csv_has_one_row_per_event_with_empty_missing_metrics() -> None:
    events = [
        {"event": "step", "step": 200, "total": 1000, "loss": 0.5, "lr": 0.0001, "grad_norm": 1.5, "epoch": 0.1},
        {"event": "eval", "step": 200, "loss": 0.61, "lr": None, "grad_norm": None, "epoch": None},
    ]

    assert format_progress_csv(events) == [
        "event,step,total,loss,lr,grad_norm,epoch",
        "step,200,1000,0.5,0.0001,1.5,0.1",
        "eval,200,,0.61,,,",
    ]


def test_progress_command_reads_the_job_progress_endpoint(capsys) -> None:
    class ProgressClient:
        def progress(self, job_id: str) -> list[dict[str, object]]:
            return [{"event": "eval", "step": 200, "loss": 0.61}]

    execute(build_parser().parse_args(["progress", "job-abc", "--csv"]), client=ProgressClient(), environ={})

    assert capsys.readouterr().out.splitlines() == ["event,step,total,loss,lr,grad_norm,epoch", "eval,200,,0.61,,,"]


DIGEST = "sha256:" + "d" * 64


def test_datasets_command_lists_entries_problems_and_unavailable_sources(capsys) -> None:
    class DatasetsClient:
        def datasets(self) -> dict[str, object]:
            return {
                "datasets": [
                    {
                        "uri": "local:pick",
                        "backends": ["local"],
                        "codebase_version": "v3.0",
                        "episodes": 416,
                        "manifest_digest": DIGEST,
                        "producer": "dataset-import",
                    },
                    {"uri": "local:old", "backends": ["local"], "problem": "meta/info.json: missing"},
                ],
                "unavailable": ["cannot list s3://bucket/datasets/: AccessDenied"],
            }

    execute(build_parser().parse_args(["datasets"]), client=DatasetsClient(), environ={})

    assert capsys.readouterr().out.splitlines() == [
        f"local:pick@{DIGEST} episodes=416 version=v3.0 backends=local producer=dataset-import",
        "local:old episodes=? version=? backends=local manifest=none problem=meta/info.json: missing",
        "UNAVAILABLE cannot list s3://bucket/datasets/: AccessDenied",
    ]


def test_artifacts_refs_names_each_published_output_and_its_consumers(capsys) -> None:
    def output(index: int, digest: str, inference: object, base_of: list[str]) -> dict[str, object]:
        return {
            "output": {"uri": f"local:out-{index}", "manifest_digest": digest},
            "job_id": f"job-{index}",
            "recipe_id": "gr00t",
            "backend": "local",
            "published_at": "2026-10-01T00:00:00Z",
            "dataset": {"type": "stored", "uri": "local:pick", "manifest_digest": DIGEST},
            "base_of": base_of,
            "inference": inference,
        }

    class ArtifactsClient:
        def artifacts(self) -> dict[str, object]:
            return {
                "outputs": [
                    output(1, DIGEST, {"staged": True, "loaded": True}, ["job-3"]),
                    output(2, DIGEST, None, []),
                ],
                "inference_unavailable": None,
            }

    execute(build_parser().parse_args(["artifacts", "refs"]), client=ArtifactsClient(), environ={})

    assert capsys.readouterr().out.splitlines() == [
        f"local:out-1@{DIGEST} job=job-1 recipe=gr00t dataset=local:pick@{DIGEST} inference=staged,loaded "
        "base_of=job-3",
        f"local:out-2@{DIGEST} job=job-2 recipe=gr00t dataset=local:pick@{DIGEST} inference=unknown",
    ]


def test_artifacts_refs_says_why_inference_use_is_unknown(capsys) -> None:
    class ArtifactsClient:
        def artifacts(self) -> dict[str, object]:
            return {"outputs": [], "inference_unavailable": "connection refused"}

    execute(build_parser().parse_args(["artifacts", "refs"]), client=ArtifactsClient(), environ={})

    assert capsys.readouterr().out.splitlines() == ["UNKNOWN inference use: connection refused"]


def test_local_doctor_uses_host_configured_roots_without_http() -> None:
    environment = FakeDoctorEnvironment()

    report = run_local_doctor(
        environment,
        {
            "TRAINING_DATASETS_ROOT": "/host/datasets",
            "TRAINING_ARTIFACTS_ROOT": "/host/checkpoints",
        },
    )

    assert environment.roots == ["/host/datasets", "/host/checkpoints"]
    assert report["advisory_only"] is True


class FakeSubmitClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object], bool]] = []

    def submit_local(self, request: dict[str, object], *, dry_run: bool = False) -> dict[str, object]:
        self.calls.append(("local", request, dry_run))
        return {"spec": {"job_id": "job-abc", "recipe_id": "gr00t", "backend": "local"}, "state": "SUBMITTED"}

    def submit_s3(self, request: dict[str, object], *, dry_run: bool = False) -> dict[str, object]:
        self.calls.append(("s3", request, dry_run))
        return {"spec": {"job_id": "job-abc", "recipe_id": "gr00t", "backend": "aws_batch"}, "state": "SUBMITTED"}


PRESET = {
    "recipe_id": "gr00t",
    "dataset": "s3:<dataset-bucket>/datasets/<dataset-version>",
    "output": "s3:<checkpoint-bucket>/published/gr00t",
    "image_digest": "sha256:image",
    "owner": "operator",
    "hyperparams": {"steps": 50000},
}


def _run(tmp_path, argv: list[str], preset: dict[str, object] = PRESET) -> FakeSubmitClient:
    request = tmp_path / "preset.json"
    request.write_text(json.dumps(preset))
    client = FakeSubmitClient()
    execute(build_parser().parse_args([argv[0], str(request), *argv[1:]]), client=client, environ={})
    return client


def test_submit_s3_applies_explicit_flags_over_file_fields(tmp_path) -> None:
    client = _run(
        tmp_path,
        [
            "submit-s3",
            "--dataset=s3:data/datasets/v1",
            "--output=s3:ckpt/published/gr00t-v1",
            "--base-checkpoint=s3:ckpt/base-models/gr00t-v1",
            "--image=registry/labs/lerobot-training@sha256:abc",
            "--dry-run",
        ],
    )

    [(route, request, dry_run)] = client.calls
    assert (route, dry_run) == ("s3", True)
    assert request == PRESET | {
        "dataset": "s3:data/datasets/v1",
        "output": "s3:ckpt/published/gr00t-v1",
        "base_checkpoint": "s3:ckpt/base-models/gr00t-v1",
        "image_digest": "registry/labs/lerobot-training@sha256:abc",
    }


def test_submit_s3_leaves_the_recommended_instance_out_of_the_request(tmp_path) -> None:
    client = _run(tmp_path, ["submit-s3"], PRESET | {"recommended_instance": "g6e.4xlarge"})

    [(_, request, _)] = client.calls
    assert request == PRESET


@pytest.mark.parametrize("command", ["submit-local", "submit-s3"])
def test_resource_flags_override_only_their_own_resource_fields(tmp_path, command) -> None:
    preset = PRESET | {"resources": {"gpu_count": 1, "vcpu": 16}}

    client = _run(tmp_path, [command, "--gpus=4", "--memory-mib=200000"], preset)

    [(_, request, _)] = client.calls
    assert request["resources"] == {"gpu_count": 4, "vcpu": 16, "memory_mib": 200000}


def test_resource_flags_take_only_integers(tmp_path, capsys) -> None:
    with pytest.raises(SystemExit):
        _run(tmp_path, ["submit-local", "--vcpu=lots"])

    assert "--vcpu: invalid int value: 'lots'" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["submit-local", "submit-s3"])
def test_smoke_flag_submits_the_unchanged_file_as_a_smoke(tmp_path, command) -> None:
    client = _run(tmp_path, [command, "--smoke"])

    [(_, request, dry_run)] = client.calls
    assert request == PRESET | {"smoke": True}
    assert dry_run is False


@pytest.mark.parametrize("reference", ["${DATASET_REF}", "s3:$DATASET_BUCKET/datasets/v1"])
def test_request_files_reject_environment_interpolation(tmp_path, reference) -> None:
    with pytest.raises(SystemExit, match=r"dataset: environment interpolation is not supported; pass --dataset"):
        _run(tmp_path, ["submit-s3"], PRESET | {"dataset": reference})


def test_training_client_routes_s3_submissions_and_dry_runs() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    client = TrainingClient(httpx.Client(transport=httpx.MockTransport(respond), base_url="http://training"))
    client.submit_s3({"recipe_id": "gr00t"})
    client.submit_s3({"recipe_id": "gr00t"}, dry_run=True)

    assert [request.url.path for request in requests] == ["/training/jobs/s3", "/training/jobs/s3/dry-run"]

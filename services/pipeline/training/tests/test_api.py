from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from lerobot_fixture import HYPERPARAMS
from manifest_fixture import CONTRACT_CONTENT, write_manifested_dataset
from pipeline_artifacts.manifest import content_digest, manifest_digest
from publication_fixture import published_record
from pydantic import ValidationError

from training.adapters.json_repository import JsonJobRepository
from training.adapters.local_artifacts import LocalArtifactStore
from training.adapters.local_dataset import LocalDatasetManifests, LocalDatasetStats
from training.adapters.presets import load_presets
from training.api.app import create_app
from training.application.artifact_report import ArtifactReporter
from training.application.catalog import BackendInfo, DatasetEntry, TrainingCatalog
from training.application.compact_submission import BackendDefaults, CompactSubmissionResolver
from training.application.doctor import DoctorCheck, DoctorReport
from training.application.errors import DatasetSourceUnavailable, NotSubmitted, PreflightError
from training.application.health import CredentialStatus, ServiceHealth
from training.application.orchestrator import Orchestrator
from training.application.ports import DatasetManifestReader, ManifestedDataset, Recipe
from training.application.preflight import Preflight
from training.application.resources import ResourceLimits, Shape
from training.application.submission import RuntimeLimits, SubmissionPlanner
from training.domain.models import (
    BackendJobState,
    CompactSubmitJob,
    JobSpec,
    JobState,
    LogPage,
    ModelStageState,
    PolicyContractSnapshot,
    StockModelStatus,
)
from training.recipes.lerobot import LeRobotRecipe


class FakeStation:
    def __call__(self) -> DoctorReport:
        return DoctorReport(checks=(DoctorCheck(name="gpu_consumers", status="PASS", evidence=("none observed",)),))


class NoOpLifecycle:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class RejectingCheck:
    def validate(self, _spec: JobSpec, _recipe: Recipe) -> None:
        raise PreflightError("checkpoint contract is incompatible")


class BrokenCheck:
    def validate(self, _spec: JobSpec, _recipe: Recipe) -> None:
        CompactSubmitJob.model_validate({})


class FakeStockModelStager:
    status_value = StockModelStatus(
        recipe_id="gr00t",
        checkpoint_uri="local:base-models/gr00t-n1.7-3b",
        repo_id="nvidia/GR00T-N1.7-3B",
        revision="a" * 40,
        state=ModelStageState.MISSING,
    )

    def list(self) -> list[StockModelStatus]:
        return [self.status_value]

    def status(self, _recipe_id: str) -> StockModelStatus:
        return self.status_value

    def stage(self, _recipe_id: str) -> StockModelStatus:
        return self.status_value.model_copy(update={"state": ModelStageState.STAGING})


class FakeBackend:
    name = "local"
    enforces_runtime_timeout = True

    def __init__(self) -> None:
        self._handles: dict[str, str] = {}
        self.not_submitted: str | None = None

    def check_submittable(self, spec: JobSpec) -> None:
        pass

    def submit(self, spec: JobSpec, argv: list[str]) -> str:
        if self.not_submitted is not None:
            raise NotSubmitted(self.not_submitted)
        self._handles[spec.job_id] = f"handle-{spec.job_id}"
        return self._handles[spec.job_id]

    def poll(self, handle: str) -> BackendJobState:
        return BackendJobState(state=JobState.RUNNING)

    def cancel(self, handle: str, reason: str) -> None:
        pass

    def logs(self, handle: str, cursor: str | None) -> LogPage:
        return LogPage(lines=(), next_cursor=None)

    def find_by_job_id(self, job_id: str) -> str | None:
        return self._handles.get(job_id)


def payload() -> dict[str, object]:
    return {
        "recipe_id": "gr00t",
        "backend": "local",
        "dataset": {"type": "stored", "uri": "local:test-dataset"},
        "output": {"uri": "local:output"},
        "hyperparams": HYPERPARAMS,
        "image_digest": "sha256:image",
        "owner": "operator",
    }


class FixedManifests:
    def read(self, _dataset_uri: str) -> ManifestedDataset:
        content = {"state": ["arm"]}
        snapshot = PolicyContractSnapshot(content=content, digest=content_digest(content))
        return ManifestedDataset("sha256:" + "d" * 64, snapshot, "sha256:" + "e" * 64, "gr00t")


class FakeS3DatasetStats:
    def has_quantile_stats(self, _dataset_uri: str) -> bool:
        return False


def make_client(
    tmp_path,
    preflight: Preflight | None = None,
    operator_token: str | None = None,
    recipes: dict[str, Recipe] | None = None,
    local_dataset_stats: LocalDatasetStats | None = None,
    manifests: DatasetManifestReader | None = None,
    s3_submissions: CompactSubmissionResolver | None = None,
    credentials: object | None = None,
    health_now: datetime = datetime(2026, 9, 2, tzinfo=UTC),
    catalog: TrainingCatalog | None = None,
    artifacts: dict[str, object] | None = None,
    submission_refusals: dict[str, str] | None = None,
    backend: FakeBackend | None = None,
) -> TestClient:
    store = JsonJobRepository(tmp_path / "jobs")
    backend = backend or FakeBackend()
    recipes = recipes or {"gr00t": LeRobotRecipe.gr00t()}
    backends: dict[str, FakeBackend] = {"local": backend}
    if s3_submissions is not None:
        backends = {**backends, "aws_batch": backend}
    job_ids = iter(f"job-{index:032x}" for index in range(1, 100))
    orchestrator = Orchestrator(
        store,
        recipes,
        backends,
        preflight or Preflight(),
        "test-sha",
        lambda: next(job_ids),
        lambda: datetime(2026, 9, 2, tzinfo=UTC),
        SubmissionPlanner(manifests=manifests or FixedManifests()),
        artifacts=artifacts,  # type: ignore[arg-type]
        submission_refusals=submission_refusals,
    )
    app = create_app(
        orchestrator,
        NoOpLifecycle(),
        recipes,
        catalog=catalog or TrainingCatalog([], [], [], FakeStation()),
        model_stager=FakeStockModelStager(),
        local_submissions=CompactSubmissionResolver(
            "local",
            recipes,
            local_dataset_stats or LocalDatasetStats(tmp_path / "datasets"),
            BackendDefaults(output_root="local:", image="labs-lerobot-train:local"),
        ),
        s3_submissions=s3_submissions,
        operator_token=operator_token,
        health=ServiceHealth(store, credentials, lambda: health_now, stale_after=timedelta(seconds=150)),
        artifact_report=ArtifactReporter(store, None),
    )
    return TestClient(app)


def test_artifacts_report_lists_published_outputs_with_their_producing_job(tmp_path) -> None:
    digest = "sha256:" + "1" * 64
    JsonJobRepository(tmp_path / "jobs").create(published_record(1, output_digest=digest))

    with make_client(tmp_path, operator_token="secret") as client:
        refused = client.get("/training/artifacts")
        report = client.get("/training/artifacts", headers={"Authorization": "Bearer secret"}).json()

    assert refused.status_code == 401
    assert report["inference_unavailable"] == "no inference service configured (training.inference_url)"
    [output] = report["outputs"]
    assert (output["output"], output["job_id"], output["inference"]) == (
        {"uri": "local:output-1", "manifest_digest": digest},
        f"job-{1:032x}",
        None,
    )


def test_submit_get_list_filter_and_recipe_discovery(tmp_path) -> None:
    with make_client(tmp_path) as client:
        submitted = client.post("/training/jobs", json=payload())
        assert submitted.status_code == 201
        record = submitted.json()

        assert record["state"] == "SUBMITTED"
        assert record["rendered_argv"][0] == "lerobot-train"
        assert record["request"] is None
        assert client.get(f"/training/jobs/{record['spec']['job_id']}").json() == record
        assert client.get("/training/jobs", params={"state": "SUBMITTED"}).json() == [record | {"stale": False}]
        assert client.get("/training/jobs", params={"backend": "other"}).json() == []
        assert [recipe["recipe_id"] for recipe in client.get("/training/recipes").json()] == ["gr00t"]


def test_recipe_discovery_exposes_defaults_and_validation_bounds(tmp_path) -> None:
    recipes: dict[str, Recipe] = {"gr00t": LeRobotRecipe.gr00t(), "pi05": LeRobotRecipe.pi05()}
    with make_client(tmp_path, recipes=recipes) as client:
        discovered = client.get("/training/recipes").json()

    assert discovered[0]["defaults"] == {
        "policy": "gr00t",
        "steps": 20000,
        "batch_size": 16,
        "learning_rate": 0.0001,
        "save_freq": 5000,
        "num_workers": 4,
        "chunk_size": 16,
        "n_action_steps": 16,
        "tune_top_llm_layers": 4,
        "dtype": "float32",
        "log_freq": 200,
        "seed": 1000,
        "eval_steps": 0,
        "max_eval_samples": 0,
    }
    assert discovered[1]["defaults"] == {
        "policy": "pi05",
        "steps": 30000,
        "batch_size": 16,
        "learning_rate": 0.000025,
        "save_freq": 5000,
        "num_workers": 4,
        "chunk_size": 16,
        "n_action_steps": 16,
        "log_freq": 200,
        "seed": 1000,
        "dtype": "float32",
        "freeze_vision_encoder": False,
        "gradient_checkpointing": False,
        "train_expert_only": False,
        "eval_steps": 0,
        "max_eval_samples": 0,
    }
    properties = discovered[0]["hyperparameters"]["properties"]
    assert "freeze_vision_encoder" not in properties
    assert "tune_top_llm_layers" in properties
    assert properties["steps"]["minimum"] == 1
    assert properties["learning_rate"]["exclusiveMinimum"] == 0
    assert properties["num_workers"] | {"default": 4, "minimum": 0, "maximum": 64} == properties["num_workers"]
    assert discovered[0]["smoke_hyperparams"] == {"steps": 100, "save_freq": 100, "log_freq": 10}


def test_local_dry_run_pins_the_dataset_manifest_without_creating_job(tmp_path) -> None:
    manifest = write_manifested_dataset(tmp_path / "datasets" / "test-dataset")
    recipes: dict[str, Recipe] = {"gr00t": LeRobotRecipe.gr00t()}
    request = {
        "recipe_id": "gr00t",
        "dataset": "local:test-dataset",
        "output": "local:test-output",
        "image_digest": "labs-lerobot-train@sha256:image",
        "owner": "operator",
        "hyperparams": {"steps": 5000},
    }
    with make_client(
        tmp_path,
        recipes=recipes,
        local_dataset_stats=LocalDatasetStats(tmp_path / "datasets"),
        manifests=LocalDatasetManifests(tmp_path / "datasets"),
    ) as client:
        response = client.post("/training/jobs/local/dry-run", json=request)
        jobs = client.get("/training/jobs").json()

    assert response.status_code == 200
    assert response.json()["spec"]["dataset"]["manifest_digest"] == manifest_digest(manifest)
    assert response.json()["spec"]["contract"]["content"] == CONTRACT_CONTENT
    assert response.json()["spec"]["hyperparams"] == recipes["gr00t"].default_hyperparams | {"steps": 5000}
    assert response.json()["rendered_argv"][0] == "lerobot-train"
    assert jobs == []


def test_s3_submit_freezes_the_manifest_contract_without_a_local_copy(tmp_path) -> None:
    recipes: dict[str, Recipe] = {"gr00t": LeRobotRecipe.gr00t()}
    request = {
        "recipe_id": "gr00t",
        "dataset": "s3:bucket/datasets/v1",
        "base_checkpoint": "s3:bucket/base-models/v1",
        "output": "s3:bucket/published/run-1",
        "image_digest": "labs-lerobot-train@sha256:image",
        "owner": "operator",
        "hyperparams": {"steps": 5000},
    }
    with make_client(
        tmp_path,
        recipes=recipes,
        s3_submissions=CompactSubmissionResolver(
            "aws_batch", recipes, FakeS3DatasetStats(), BackendDefaults(output_root="s3:bucket/published/")
        ),
    ) as client:
        response = client.post("/training/jobs/s3", json=request)
        stored = client.get(f"/training/jobs/{response.json()['spec']['job_id']}").json()

    assert response.status_code == 201
    record = response.json()
    assert record["spec"]["backend"] == "aws_batch"
    assert record["spec"]["contract"]["content"] == {"state": ["arm"]}
    assert record["spec"]["base_checkpoint"]["uri"] == "s3:bucket/base-models/v1"
    assert stored["request"] == CompactSubmitJob.model_validate(request).model_dump(mode="json")


def test_a_second_submit_to_a_taken_output_is_409_naming_it(tmp_path) -> None:
    with make_client(tmp_path) as client:
        first = client.post("/training/jobs", json=payload()).json()
        second = client.post("/training/jobs", json=payload())

    assert second.status_code == 409
    assert second.json()["code"] == "output_taken"
    assert "local:output" in second.json()["detail"]
    assert first["spec"]["job_id"] in second.json()["detail"]


def test_an_output_the_store_cannot_publish_is_422_before_any_job_is_recorded(tmp_path) -> None:
    artifacts = {"local": LocalArtifactStore(tmp_path / "artifacts")}
    with make_client(tmp_path, artifacts=artifacts) as client:
        response = client.post("/training/jobs", json=payload() | {"output": {"uri": "local:../escape"}})
        jobs = client.get("/training/jobs").json()

    assert response.status_code == 422
    assert response.json()["code"] == "preflight_failed"
    assert "local:../escape" in response.json()["detail"]
    assert jobs == []


S3_COMPACT_REQUEST = {
    "recipe_id": "gr00t",
    "dataset": "s3:bucket/datasets/v1",
    "base_checkpoint": "s3:bucket/base-models/v1",
    "output": "s3:bucket/published/run-1",
    "image_digest": "labs-lerobot-train@sha256:image",
    "owner": "operator",
}


class UnreachableS3DatasetStats:
    def has_quantile_stats(self, _dataset_uri: str) -> bool:
        raise AssertionError("a refused submission must not reach S3")


def test_refused_cloud_submission_is_403_on_every_submit_route(tmp_path: Path) -> None:
    recipes: dict[str, Recipe] = {"gr00t": LeRobotRecipe.gr00t()}
    refusal = {
        "code": "submission_refused",
        "detail": "submission to backend 'aws_batch' is refused: set allow_cloud_submit",
    }
    with make_client(
        tmp_path,
        recipes=recipes,
        s3_submissions=CompactSubmissionResolver(
            "aws_batch", recipes, UnreachableS3DatasetStats(), BackendDefaults(output_root="s3:bucket/published/")
        ),
        submission_refusals={"aws_batch": "set allow_cloud_submit"},
    ) as client:
        compact_response = client.post("/training/jobs/s3", json=S3_COMPACT_REQUEST)
        full_response = client.post("/training/jobs", json=payload() | {"backend": "aws_batch"})
        local_response = client.post("/training/jobs", json=payload())
        jobs = client.get("/training/jobs").json()

    assert compact_response.status_code == 403
    assert compact_response.json() == refusal
    assert full_response.status_code == 403
    assert full_response.json() == refusal
    assert local_response.status_code == 201
    assert [job["spec"]["backend"] for job in jobs] == ["local"]


def test_dry_run_to_a_refused_backend_still_previews_the_job(tmp_path: Path) -> None:
    recipes: dict[str, Recipe] = {"gr00t": LeRobotRecipe.gr00t()}
    with make_client(
        tmp_path,
        recipes=recipes,
        s3_submissions=CompactSubmissionResolver(
            "aws_batch", recipes, FakeS3DatasetStats(), BackendDefaults(output_root="s3:bucket/published/")
        ),
        submission_refusals={"aws_batch": "set allow_cloud_submit"},
    ) as client:
        response = client.post("/training/jobs/s3/dry-run", json=S3_COMPACT_REQUEST)

    assert response.status_code == 200
    assert response.json()["spec"]["backend"] == "aws_batch"


def test_operator_token_protects_training_routes_but_not_health(tmp_path) -> None:
    with make_client(tmp_path, operator_token="secret") as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/training/jobs").status_code == 401
        assert client.get("/training/jobs", headers={"Authorization": "Bearer secret"}).status_code == 200


class ExpiredCredentials:
    def probe(self) -> CredentialStatus:
        return CredentialStatus(
            ok=False,
            source="static",
            error="ClientError: ExpiredTokenException",
            checked_at=datetime(2026, 9, 23, tzinfo=UTC),
        )


def test_health_is_degraded_with_its_cause_behind_the_operator_token(tmp_path) -> None:
    with make_client(tmp_path, operator_token="secret", credentials=ExpiredCredentials()) as client:
        assert client.get("/health").status_code == 401
        response = client.get("/health", headers={"Authorization": "Bearer secret"})

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["reasons"] == ["AWS credentials failed: ClientError: ExpiredTokenException"]
    assert response.json()["credentials"]["source"] == "static"


def test_listed_jobs_flag_records_nothing_has_updated_for_ten_poll_intervals(tmp_path) -> None:
    with make_client(tmp_path, health_now=datetime(2026, 9, 2, 1, tzinfo=UTC)) as client:
        client.post("/training/jobs", json=payload())
        [listed] = client.get("/training/jobs").json()
        health = client.get("/health").json()

    assert listed["stale"] is True
    assert [job["job_id"] for job in health["stale_jobs"]] == [listed["spec"]["job_id"]]
    assert health["reasons"] == [f"reconciliation stalled for {listed['spec']['job_id']}"]


def test_stock_model_discovery_status_and_stage(tmp_path) -> None:
    with make_client(tmp_path) as client:
        listed = client.get("/training/models")
        status_response = client.get("/training/models/gr00t")
        staged = client.post("/training/models/gr00t/stage")

        assert listed.status_code == 200
        assert listed.json()[0]["state"] == "MISSING"
        assert status_response.json()["repo_id"] == "nvidia/GR00T-N1.7-3B"
        assert staged.status_code == 202
        assert staged.json()["state"] == "STAGING"


def test_unknown_submit_fields_are_422_and_missing_job_is_404(tmp_path) -> None:
    with make_client(tmp_path) as client:
        invalid = payload() | {"unused": True}

        invalid_response = client.post("/training/jobs", json=invalid)
        missing_response = client.get("/training/jobs/job-does-not-exist")

        assert invalid_response.status_code == 422
        assert invalid_response.json()["code"] == "validation_error"
        assert isinstance(invalid_response.json()["detail"], list)
        assert missing_response.status_code == 404
        assert missing_response.json() == {
            "code": "job_not_found",
            "detail": "job job-does-not-exist not found",
        }


def test_unknown_recipe_and_backend_are_translated_to_422(tmp_path) -> None:
    with make_client(tmp_path) as client:
        unknown_recipe = payload() | {"recipe_id": "missing"}
        unknown_backend = payload() | {"backend": "missing"}

        recipe_response = client.post("/training/jobs", json=unknown_recipe)
        backend_response = client.post("/training/jobs", json=unknown_backend)

        assert recipe_response.status_code == 422
        assert recipe_response.json() == {"code": "unknown_recipe", "detail": "unknown recipe missing"}
        assert backend_response.status_code == 422
        assert backend_response.json() == {"code": "unknown_backend", "detail": "unknown backend missing"}


def test_preflight_failure_is_translated_to_422(tmp_path) -> None:
    preflight = Preflight(deterministic_checks=(RejectingCheck(),))
    with make_client(tmp_path, preflight) as client:
        response = client.post("/training/jobs", json=payload())

        assert response.status_code == 422
        assert response.json() == {
            "code": "preflight_failed",
            "detail": "checkpoint contract is incompatible",
        }


def test_a_job_the_backend_never_submitted_is_a_bad_gateway(tmp_path) -> None:
    backend = FakeBackend()
    backend.not_submitted = "launch document write denied"
    with make_client(tmp_path, backend=backend) as client:
        response = client.post("/training/jobs", json=payload())

    assert response.status_code == 502
    assert response.json() == {"code": "not_submitted", "detail": "launch document write denied"}


def test_a_compact_request_failing_spec_validation_is_an_invalid_job_spec(tmp_path) -> None:
    write_manifested_dataset(tmp_path / "datasets" / "test-dataset")
    request = {
        "recipe_id": "gr00t",
        "dataset": "local:test-dataset",
        "output": "local:test-output",
        "owner": "operator",
        "hyperparams": {"steps": 5000, "log_freq": 10000},
    }
    with make_client(tmp_path, manifests=LocalDatasetManifests(tmp_path / "datasets")) as client:
        response = client.post("/training/jobs/local/dry-run", json=request)

    assert response.status_code == 422
    assert response.json() == {"code": "invalid_job_spec", "detail": "log_freq 10000 exceeds steps 5000"}


def test_a_server_side_validation_error_is_not_blamed_on_the_caller(tmp_path) -> None:
    with (
        make_client(tmp_path, Preflight(deterministic_checks=(BrokenCheck(),))) as client,
        pytest.raises(ValidationError),
    ):
        client.post("/training/jobs", json=payload())


def test_cancel_and_logs_routes(tmp_path) -> None:
    with make_client(tmp_path) as client:
        record = client.post("/training/jobs", json=payload()).json()
        job_id = record["spec"]["job_id"]

        cancelled = client.post(f"/training/jobs/{job_id}/cancel")
        logs = client.get(f"/training/jobs/{job_id}/logs")

        assert cancelled.status_code == 200
        assert cancelled.json()["state"] in {"CANCELLING", "CANCELLED"}
        assert logs.status_code == 200
        assert set(logs.json()) == {"lines", "next_cursor"}


def test_publish_retry_rejects_jobs_outside_publish_failed(tmp_path) -> None:
    with make_client(tmp_path) as client:
        record = client.post("/training/jobs", json=payload()).json()

        response = client.post(f"/training/jobs/{record['spec']['job_id']}/publish")

        assert response.status_code == 409
        assert response.json()["code"] == "invalid_publication_state"


def test_progress_endpoint_returns_parsed_run_events(tmp_path) -> None:
    with make_client(tmp_path) as client:
        job_id = client.post("/training/jobs", json=payload()).json()["spec"]["job_id"]

        response = client.get(f"/training/jobs/{job_id}/progress")

    assert response.status_code == 200
    assert response.json() == []


class ProgressLines:
    def output_taken(self, spec: JobSpec) -> bool:
        return False

    def progress_lines(self, spec: JobSpec) -> list[str]:
        return [json.dumps({"event": "step", "step": step, "loss": 1 / step}) for step in (1, 2, 3)]


def test_progress_after_returns_only_events_the_caller_does_not_hold(tmp_path) -> None:
    with make_client(tmp_path, artifacts={"local": ProgressLines()}) as client:
        job_id = client.post("/training/jobs", json=payload()).json()["spec"]["job_id"]

        steps = [event["step"] for event in client.get(f"/training/jobs/{job_id}/progress", params={"after": 1}).json()]
        rejected = client.get(f"/training/jobs/{job_id}/progress", params={"after": -1})

    assert steps == [2, 3]
    assert rejected.status_code == 422


class FixedLister:
    def entries(self) -> list[DatasetEntry]:
        return [DatasetEntry(uri="local:pick", backends=("local",), codebase_version="v3.0", episodes=416)]


class UnreachableLister:
    def entries(self) -> list[DatasetEntry]:
        raise DatasetSourceUnavailable("cannot list s3://bucket/datasets/: AccessDenied")


def test_catalog_serves_backends_presets_datasets_and_the_station(tmp_path) -> None:
    runtime = RuntimeLimits()
    catalog = TrainingCatalog(
        [
            BackendInfo(
                name="local",
                image="labs-lerobot-train:local",
                output_root="local:",
                runtime=runtime,
                progress_refresh_seconds=5,
                resources=ResourceLimits(
                    defaults={1: Shape(vcpu=24, memory_mib=100000)}, maximum=Shape(vcpu=24, memory_mib=100000)
                ),
            )
        ],
        load_presets(Path(__file__).parents[1] / "examples"),
        [FixedLister(), UnreachableLister()],
        FakeStation(),
    )

    with make_client(tmp_path, catalog=catalog) as client:
        backends = client.get("/training/backends").json()
        presets = {
            item["name"]: (item["backend"], item["recommended_instance"])
            for item in client.get("/training/presets").json()
        }
        datasets = client.get("/training/datasets").json()
        station = client.get("/training/station").json()

    assert backends == [
        {
            "name": "local",
            "image": "labs-lerobot-train:local",
            "output_root": "local:",
            "runtime": {
                "default_seconds": 86400,
                "maximum_seconds": 172800,
                "smoke_maximum_seconds": 3600,
                "caps_full_runs": True,
            },
            "progress_refresh_seconds": 5,
            "resources": {
                "defaults": {"1": {"vcpu": 24, "memory_mib": 100000}},
                "maximum": {"vcpu": 24, "memory_mib": 100000},
            },
            "queue": None,
        }
    ]
    assert presets == {
        "gr00t-aws-1gpu-48gb": ("aws_batch", "g6e.4xlarge"),
        "gr00t-aws-1gpu-96gb": ("aws_batch", "g7e.4xlarge"),
        "gr00t-aws-8gpu-48gb": ("aws_batch", "g6e.48xlarge"),
        "gr00t-aws-8gpu-96gb": ("aws_batch", "g7e.48xlarge"),
        "gr00t-local-1gpu-48gb": ("local", None),
        "gr00t-local-1gpu-32gb": ("local", None),
        "gr00t-local-1gpu-96gb": ("local", None),
        "pi05-aws-1gpu-48gb": ("aws_batch", "g6e.4xlarge"),
        "pi05-aws-1gpu-96gb": ("aws_batch", "g7e.4xlarge"),
        "pi05-aws-8gpu-48gb": ("aws_batch", "g6e.48xlarge"),
        "pi05-aws-8gpu-96gb": ("aws_batch", "g7e.48xlarge"),
        "pi05-local-1gpu-48gb": ("local", None),
        "pi05-local-1gpu-96gb": ("local", None),
        "molmoact2-aws-1gpu-48gb": ("aws_batch", "g6e.4xlarge"),
        "molmoact2-aws-1gpu-96gb": ("aws_batch", "g7e.4xlarge"),
        "molmoact2-aws-8gpu-48gb": ("aws_batch", "g6e.48xlarge"),
        "molmoact2-aws-8gpu-96gb": ("aws_batch", "g7e.48xlarge"),
        "molmoact2-local-1gpu-32gb": ("local", None),
        "molmoact2-local-1gpu-48gb": ("local", None),
        "molmoact2-local-1gpu-96gb": ("local", None),
    }
    assert [item["uri"] for item in datasets["datasets"]] == ["local:pick"]
    assert datasets["unavailable"] == ["cannot list s3://bucket/datasets/: AccessDenied"]
    assert station["checks"][0]["name"] == "gpu_consumers"

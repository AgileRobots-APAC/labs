from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pipeline_artifacts.dataset_structure import DatasetInventory, EpisodeMeta
from pipeline_artifacts.manifest import content_digest

from training.adapters.json_repository import JsonJobRepository
from training.application.dataset_integrity import DatasetStructureCheck
from training.application.errors import PreflightError
from training.application.orchestrator import Orchestrator
from training.application.ports import ManifestedDataset
from training.application.preflight import Preflight
from training.application.submission import SubmissionPlanner, SubmitJob
from training.domain.models import PolicyContractSnapshot
from training.recipes.lerobot import LeRobotRecipe

CONTRACT: dict[str, Any] = {
    "state": {"arm": {"start": 0, "end": 3}, "gripper": {"start": 3, "end": 4}},
    "action": {"arm": {"start": 0, "end": 2}},
    "video": {"head": {"original_key": "observation.images.head"}},
    "annotation": {"human.task_description": {"original_key": "task_index"}},
}


def _dataset_missing_its_data_file() -> DatasetInventory:
    # the structural checks themselves are exercised in pipeline-artifacts' test_dataset_structure.py;
    # this is only enough of a defect to prove DatasetStructureCheck surfaces one as a PreflightError
    video = {"observation.images.head": (0, 0)}
    return DatasetInventory(
        episodes=(EpisodeMeta(index=0, task="pick", length=10, data_file=(0, 0), video_files=video),),
        info={
            "codebase_version": "v3.0",
            "total_episodes": 1,
            "total_frames": 10,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": {
                "observation.state": {"dtype": "float32", "shape": [4]},
                "action": {"dtype": "float32", "shape": [2]},
                "observation.images.head": {
                    "dtype": "video",
                    "shape": [480, 640, 3],
                    "info": {"video.height": 480, "video.width": 640, "video.channels": 3},
                },
                "task_index": {"dtype": "int64", "shape": [1]},
            },
        },
        stats={
            "observation.state": {"mean": [0.0] * 4, "std": [1.0] * 4, "min": [-1.0] * 4, "max": [1.0] * 4},
            "action": {"mean": [0.0] * 2, "std": [1.0] * 2, "min": [-1.0] * 2, "max": [1.0] * 2},
        },
        files={},  # data/chunk-000/file-000.parquet, referenced above, is never written
    )


class ContractManifests:
    def read(self, dataset_uri: str) -> ManifestedDataset:
        snapshot = PolicyContractSnapshot(content=CONTRACT, digest=content_digest(CONTRACT))
        return ManifestedDataset("sha256:" + "d" * 64, snapshot, "sha256:" + "e" * 64, "gr00t")


class StaticInventory:
    def __init__(self, inventory: DatasetInventory) -> None:
        self._inventory = inventory

    def read(self, dataset_uri: str) -> DatasetInventory:
        return self._inventory


def test_a_defective_dataset_is_rejected_before_the_record_exists(tmp_path) -> None:
    store = JsonJobRepository(tmp_path)
    orchestrator = Orchestrator(
        repository=store,
        recipes={"gr00t": LeRobotRecipe.gr00t()},
        backends={"local": object()},  # type: ignore[dict-item]
        preflight=Preflight(
            deterministic_checks=(),
            environmental_checks=(DatasetStructureCheck(StaticInventory(_dataset_missing_its_data_file())),),
        ),
        service_sha="test",
        new_job_id=lambda: "job-1",
        now=lambda: datetime(2026, 9, 24, tzinfo=UTC),
        planner=SubmissionPlanner(manifests=ContractManifests()),
    )
    command = SubmitJob.model_validate(
        {
            "recipe_id": "gr00t",
            "backend": "local",
            "dataset": {"type": "stored", "uri": "local:boxes"},
            "output": {"uri": "local:gr00t-poc"},
            "hyperparams": LeRobotRecipe.gr00t().default_hyperparams,
            "image_digest": "sha256:image",
            "owner": "operator",
        }
    )

    with pytest.raises(PreflightError, match=r"dataset local:boxes failed structural checks: data/chunk-000"):
        orchestrator.submit(command)

    assert store.list() == []

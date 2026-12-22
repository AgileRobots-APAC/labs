from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

import pytest

factory = pytest.importorskip("lerobot.datasets.factory", reason="runs in the lerobot sidecar venv")
draccus = pytest.importorskip("draccus")
default_configs = pytest.importorskip("lerobot.configs.default")

from pipeline_artifacts.dataset_structure import EpisodeMeta  # noqa: E402

from training.application.split import assign_split, listed_episodes  # noqa: E402
from training.domain.models import JobSpec, SplitRequest  # noqa: E402
from training.recipes.lerobot import LeRobotRecipe  # noqa: E402


class RecordingDataset:
    created: ClassVar[list[list[int]]] = []

    def __init__(self, repo_id: str, *, episodes: list[int], **_: object) -> None:
        RecordingDataset.created.append(list(episodes))
        self.meta = SimpleNamespace(camera_keys=[])


def test_lerobot_holds_out_exactly_the_rendered_eval_set(monkeypatch) -> None:
    tasks = ["pick"] * 17 + ["place"] * 9 + ["pick"] * 6
    episodes = tuple(EpisodeMeta(index=index, task=task, length=100) for index, task in enumerate(tasks))
    split = assign_split(episodes, SplitRequest(eval_fraction=0.2, test_fraction=0.15, seed=11))
    spec = JobSpec.model_validate(
        {
            "job_id": "job-split",
            "recipe_id": "gr00t",
            "backend": "local",
            "dataset": {"type": "stored", "uri": "local:boxes", "manifest_digest": "sha256:" + "d" * 64},
            "output": {"uri": "local:gr00t-poc"},
            "hyperparams": LeRobotRecipe.gr00t().default_hyperparams,
            "contract": {"content": {}, "digest": "sha256:unchecked"},
            "image_digest": "sha256:image",
            "trainer_version": "lerobot==0.7.0",
            "policy_interface_digest": "sha256:" + "e" * 64,
            "split": split,
            "episodes": listed_episodes(split),
        }
    )
    dataset_flags = [
        argument.removeprefix("--dataset.")
        for argument in LeRobotRecipe.gr00t().render(spec)
        if argument.startswith(("--dataset.episodes=", "--dataset.eval_split="))
    ]
    arguments = ["--repo_id=boxes", *(f"--{flag}" for flag in dataset_flags)]
    dataset_config = draccus.parse(default_configs.DatasetConfig, args=arguments)
    full_dataset = SimpleNamespace(
        episodes=dataset_config.episodes,
        num_episodes=len(tasks),
        meta=SimpleNamespace(episodes={"tasks": [[task] for task in tasks]}),
    )
    monkeypatch.setattr(factory, "make_dataset", lambda cfg: full_dataset)
    monkeypatch.setattr(factory, "resolve_delta_timestamps", lambda *_: None)
    monkeypatch.setattr(factory, "LeRobotDataset", RecordingDataset)
    dataset_config.image_transforms.enable = False
    dataset_config.use_imagenet_stats = False
    RecordingDataset.created.clear()

    factory.make_train_eval_datasets(SimpleNamespace(dataset=dataset_config, trainable_config=None, tolerance_s=1e-4))

    train, evaluation = RecordingDataset.created
    assert sorted(evaluation) == list(split.eval)
    assert sorted(train) == list(split.train)
    assert not (set(train) | set(evaluation)) & set(split.test)

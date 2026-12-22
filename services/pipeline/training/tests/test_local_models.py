from __future__ import annotations

import time
from pathlib import Path

from training.adapters.local_models import LocalStockModelStager
from training.domain.models import ModelStageState
from training.recipes.lerobot import LeRobotRecipe


def wait_until_finished(stager: LocalStockModelStager, recipe_id: str) -> None:
    deadline = time.monotonic() + 1
    while stager.status(recipe_id).state is ModelStageState.STAGING and time.monotonic() < deadline:
        time.sleep(0.001)


def test_stage_downloads_pinned_source_to_stock_checkpoint_path(tmp_path: Path) -> None:
    calls: list[tuple[str, str, Path]] = []

    def stage_model(repo_id: str, revision: str, destination: str | Path) -> Path:
        target = Path(destination)
        calls.append((repo_id, revision, target))
        target.mkdir(parents=True)
        (target / ".stage_complete").touch()
        (target / ".artifact-source.json").write_text(f'{{"repo_id":"{repo_id}","revision":"{revision}"}}\n')
        return target

    stager = LocalStockModelStager(tmp_path, {"gr00t": LeRobotRecipe.gr00t()}, stage_model)

    assert stager.status("gr00t").state is ModelStageState.MISSING
    assert stager.stage("gr00t").state is ModelStageState.STAGING
    wait_until_finished(stager, "gr00t")

    assert stager.status("gr00t").state is ModelStageState.READY
    assert calls == [
        (
            "nvidia/GR00T-N1.7-3B",
            "2fc962b973bccdd5d8ce4f67cc63b264d6886495",
            tmp_path / "gr00t" / "base-models" / "gr00t-n1.7-3b",
        )
    ]


def test_published_stock_checkpoint_is_already_ready(tmp_path: Path) -> None:
    target = tmp_path / "pi05" / "base-models" / "pi05-base"
    target.mkdir(parents=True)
    (target / ".publication_complete").touch()
    stager = LocalStockModelStager(tmp_path, {"pi05": LeRobotRecipe.pi05()})

    assert stager.status("pi05").state is ModelStageState.READY


def test_stage_surfaces_download_error(tmp_path: Path) -> None:
    def fail(*_args: object) -> Path:
        raise PermissionError("HF access denied")

    stager = LocalStockModelStager(tmp_path, {"pi05": LeRobotRecipe.pi05()}, fail)

    stager.stage("pi05")
    wait_until_finished(stager, "pi05")

    status = stager.status("pi05")
    assert status.state is ModelStageState.ERROR
    assert status.message == "HF access denied"

from __future__ import annotations

import pytest

from training.domain.trackio_project import trackio_project


@pytest.mark.parametrize("project", ["labs", "Labs-Training_2", "-", "_"])
def test_a_name_trackio_stores_as_given_is_accepted(project: str) -> None:
    assert trackio_project(project) == project


@pytest.mark.parametrize("project", ["", "my.model", "labs training", "café", "labs/run"])
def test_a_name_trackio_would_rename_on_disk_is_refused(project: str) -> None:
    with pytest.raises(ValueError, match="letters, digits"):
        trackio_project(project)


@pytest.mark.parametrize(
    "project",
    [
        "registry-labs",
        "pick_system",
        "pick_configs",
        "pick_traces",
        "pick_artifacts",
        "pick_artifact_versions",
        "pick_artifact_aliases",
        "pick_run_artifact_links",
        "pick_external_run_artifact_links",
    ],
)
def test_a_name_trackio_reserves_is_refused(project: str) -> None:
    with pytest.raises(ValueError, match="reserved by Trackio"):
        trackio_project(project)


def test_a_reserved_word_elsewhere_in_the_name_is_accepted() -> None:
    assert trackio_project("system_labs-registry") == "system_labs-registry"

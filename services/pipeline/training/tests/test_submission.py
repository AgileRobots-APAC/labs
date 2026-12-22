from __future__ import annotations

from dataclasses import replace

import pytest
from pipeline_artifacts.dataset_structure import DatasetInventory, EpisodeMeta

from training.application.errors import InvalidJobSpec, PreflightError
from training.application.ports import ManifestedDataset
from training.application.resources import MemoryHold, ResourceLimits, Shape
from training.application.split import assign_split
from training.application.submission import RuntimeLimits, SubmissionPlanner, SubmitJob
from training.domain.models import (
    ComputeResources,
    JobState,
    JobTracking,
    PolicyContractSnapshot,
    SplitRequest,
)
from training.recipes.lerobot import LeRobotRecipe

EPISODES = tuple(EpisodeMeta(index=index, task=("pick", "place")[index % 2], length=300) for index in range(10))
LIMITS = RuntimeLimits(default_seconds=86400, maximum_seconds=172800, smoke_maximum_seconds=3600)


class Inventory:
    def __init__(self) -> None:
        self.reads: list[str] = []

    def read(self, dataset_uri: str) -> DatasetInventory:
        self.reads.append(dataset_uri)
        return DatasetInventory(episodes=EPISODES)


MANIFEST_DIGEST = "sha256:" + "d" * 64
INTERFACE_DIGEST = "sha256:" + "e" * 64
MANIFEST_CONTRACT = PolicyContractSnapshot(content={"version": 1}, digest="sha256:" + "c" * 64)


class Manifests:
    def __init__(self) -> None:
        self.reads: list[str] = []

    def read(self, dataset_uri: str) -> ManifestedDataset:
        self.reads.append(dataset_uri)
        return ManifestedDataset(MANIFEST_DIGEST, MANIFEST_CONTRACT, INTERFACE_DIGEST, "gr00t")


def command(**updates: object) -> SubmitJob:
    return SubmitJob.model_validate(
        {
            "recipe_id": "gr00t",
            "backend": "local",
            "dataset": {"type": "stored", "uri": "local:boxes"},
            "output": {"uri": "local:gr00t-poc"},
            "hyperparams": LeRobotRecipe.gr00t().default_hyperparams | {"batch_size": 64},
            "image_digest": "sha256:image",
            "owner": "operator",
        }
        | updates
    )


def planner(inventory: Inventory | None = None, manifests: Manifests | None = None) -> SubmissionPlanner:
    return SubmissionPlanner(
        {"local": LIMITS}, inventory or Inventory(), {"local": "local:smoke"}, manifests=manifests or Manifests()
    )


def test_a_lerobot_run_pins_the_dataset_manifest_and_freezes_its_contract() -> None:
    manifests = Manifests()

    spec = planner(manifests=manifests).plan(command(), LeRobotRecipe.gr00t(), "job-1")

    assert manifests.reads == ["local:boxes"]
    assert spec.spec_version == 4
    assert spec.dataset.manifest_digest == MANIFEST_DIGEST
    assert spec.contract == MANIFEST_CONTRACT
    assert spec.policy_interface_digest == INTERFACE_DIGEST


def test_a_spec_pins_the_trainer_version_of_its_recipe_at_submission() -> None:
    recipe = replace(LeRobotRecipe.gr00t(), trainer_version="lerobot==9.9.9")

    spec = planner().plan(command(), recipe, "job-1")

    assert spec.trainer_version == "lerobot==9.9.9"


def test_a_submitted_contract_that_disagrees_with_the_manifest_is_refused() -> None:
    request = command(contract={"content": {"version": 2}, "digest": "sha256:" + "e" * 64})

    with pytest.raises(PreflightError, match="does not match the dataset manifest's sha256:c"):
        planner().plan(request, LeRobotRecipe.gr00t(), "job-1")


def test_a_pin_matching_the_manifest_on_disk_is_kept() -> None:
    request = command(dataset={"type": "stored", "uri": "local:boxes", "manifest_digest": MANIFEST_DIGEST})

    spec = planner().plan(request, LeRobotRecipe.gr00t(), "job-1")

    assert spec.dataset.manifest_digest == MANIFEST_DIGEST


def test_a_pin_that_differs_from_the_manifest_on_disk_is_refused() -> None:
    pinned = "sha256:" + "a" * 64
    request = command(dataset={"type": "stored", "uri": "local:boxes", "manifest_digest": pinned})

    with pytest.raises(PreflightError, match=f"pinned {pinned}.*now {MANIFEST_DIGEST}"):
        planner().plan(request, LeRobotRecipe.gr00t(), "job-1")


def test_a_dataset_built_for_another_policy_type_is_refused() -> None:
    request = command(recipe_id="pi05", hyperparams=LeRobotRecipe.pi05().default_hyperparams)

    with pytest.raises(PreflightError, match="built for gr00t, not pi05"):
        planner().plan(request, LeRobotRecipe.pi05(), "job-1")


def test_hyperparameters_for_another_family_are_refused() -> None:
    request = command(recipe_id="pi05")

    with pytest.raises(PreflightError, match="hyperparams are for gr00t, not recipe pi05"):
        planner().plan(request, LeRobotRecipe.pi05(), "job-1")


def test_a_lerobot_run_needs_a_manifest_reader() -> None:
    with pytest.raises(PreflightError, match="requires a dataset manifest reader"):
        SubmissionPlanner({"local": LIMITS}, Inventory()).plan(command(), LeRobotRecipe.gr00t(), "job-1")


def test_a_full_run_keeps_the_request_and_resolves_defaults_without_reading_the_dataset() -> None:
    inventory = Inventory()
    recipe = LeRobotRecipe.gr00t()
    request = command()

    spec = planner(inventory).plan(request, recipe, "job-1")

    assert spec.job_id == "job-1"
    assert spec.base_checkpoint == recipe.stock_base_checkpoint
    assert spec.runtime_timeout_seconds == 86400
    assert spec.hyperparams == request.hyperparams
    assert spec.output == request.output
    assert spec.episodes is None and spec.split is None
    assert inventory.reads == []


@pytest.mark.parametrize("smoke", [False, True])
def test_a_timeout_above_the_deployment_maximum_is_rejected(smoke: bool) -> None:
    with pytest.raises(PreflightError, match="deployment maximum 172800"):
        planner().plan(command(smoke=smoke, runtime_timeout_seconds=172801), LeRobotRecipe.gr00t(), "job-1")


@pytest.mark.parametrize("requested", [None, 3601])
def test_a_smoke_caps_the_full_run_timeout_to_the_smoke_maximum(requested: int | None) -> None:
    spec = planner().plan(command(smoke=True, runtime_timeout_seconds=requested), LeRobotRecipe.gr00t(), "job-1")

    assert spec.runtime_timeout_seconds == 3600


def uncapped_planner() -> SubmissionPlanner:
    limits = {"local": replace(LIMITS, caps_full_runs=False)}
    return SubmissionPlanner(limits, Inventory(), {"local": "local:smoke"}, manifests=Manifests())


def test_a_backend_that_does_not_cap_full_runs_leaves_them_uncapped() -> None:
    spec = uncapped_planner().plan(command(), LeRobotRecipe.gr00t(), "job-1")

    assert spec.runtime_timeout_seconds is None


def test_a_backend_that_does_not_cap_full_runs_still_caps_its_smoke_runs() -> None:
    spec = uncapped_planner().plan(command(smoke=True), LeRobotRecipe.gr00t(), "job-1")

    assert spec.runtime_timeout_seconds == 3600


@pytest.mark.parametrize("smoke", [False, True])
def test_a_backend_that_does_not_cap_full_runs_refuses_a_requested_cap(smoke: bool) -> None:
    with pytest.raises(PreflightError, match="takes no runtime_timeout_seconds"):
        uncapped_planner().plan(command(smoke=smoke, runtime_timeout_seconds=3600), LeRobotRecipe.gr00t(), "job-1")


def test_a_smoke_caps_steps_and_episodes_and_writes_under_the_scheme_smoke_root() -> None:
    spec = planner().plan(command(smoke=True), LeRobotRecipe.gr00t(), "job-1")

    assert (spec.hyperparams.steps, spec.hyperparams.save_freq, spec.hyperparams.log_freq) == (100, 100, 10)
    assert spec.hyperparams.batch_size == 64
    assert spec.episodes == (0, 1, 2, 3)
    assert spec.output.uri == "local:smoke/job-1"


def test_a_smoke_without_a_configured_root_is_rejected() -> None:
    with pytest.raises(PreflightError, match="no smoke output root for scheme local"):
        SubmissionPlanner(datasets=Inventory(), manifests=Manifests()).plan(
            command(smoke=True), LeRobotRecipe.gr00t(), "job-1"
        )


def test_a_split_lists_train_and_eval_episodes_and_never_test_episodes() -> None:
    split_request = {"eval_fraction": 0.25, "test_fraction": 0.2, "seed": 9}

    spec = planner().plan(command(split=split_request), LeRobotRecipe.gr00t(), "job-1")

    split = spec.split
    assert split == assign_split(EPISODES, SplitRequest.model_validate(split_request))
    assert spec.episodes == split.train + split.eval
    assert split.test and not set(spec.episodes) & set(split.test)


def test_a_smoke_of_a_split_run_evaluates_once_at_the_end_on_eval_episodes() -> None:
    hyperparams = LeRobotRecipe.gr00t().default_hyperparams | {"batch_size": 64, "eval_steps": 1000}
    request = command(smoke=True, hyperparams=hyperparams, split={"eval_fraction": 0.25, "seed": 1})

    spec = planner().plan(request, LeRobotRecipe.gr00t(), "job-1")

    assert spec.hyperparams.eval_steps == spec.hyperparams.steps == 100
    assert set(spec.episodes) - set(spec.split.train) <= set(spec.split.eval)
    assert set(spec.episodes) & set(spec.split.eval)


def test_a_split_needs_a_dataset_inventory_reader() -> None:
    with pytest.raises(PreflightError, match="requires a dataset inventory reader"):
        SubmissionPlanner(manifests=Manifests()).plan(
            command(split={"eval_fraction": 0.2}), LeRobotRecipe.gr00t(), "job-1"
        )


def test_a_spec_failing_its_own_cross_checks_is_an_invalid_job_spec() -> None:
    hyperparams = LeRobotRecipe.gr00t().default_hyperparams | {"eval_steps": 400}

    with pytest.raises(InvalidJobSpec) as raised:
        planner().plan(command(hyperparams=hyperparams), LeRobotRecipe.gr00t(), "job-1")

    assert raised.value.reasons == ("eval_steps 400 needs a split with eval episodes",)


class TagPinner:
    def pin(self, image: str) -> str:
        return f"sha256:pinned-{image}"


def test_a_backend_with_a_pinner_records_the_pinned_image_and_others_keep_the_request() -> None:
    pinning = SubmissionPlanner(
        {"local": LIMITS}, Inventory(), image_pinners={"local": TagPinner()}, manifests=Manifests()
    )

    local = pinning.plan(command(image_digest="labs-lerobot-train:local"), LeRobotRecipe.gr00t(), "job-1")
    batch = pinning.plan(command(backend="aws_batch", image_digest="repo@sha256:x"), LeRobotRecipe.gr00t(), "job-2")

    assert local.image_digest == "sha256:pinned-labs-lerobot-train:local"
    assert batch.image_digest == "repo@sha256:x"


def test_resources_are_resolved_by_the_submitting_backend_and_frozen_in_the_spec() -> None:
    limits = {
        "aws_batch": ResourceLimits(defaults={4: Shape(vcpu=46, memory_mib=360000)}),
        "local": ResourceLimits(defaults={4: Shape(vcpu=32, memory_mib=100000)}),
    }
    resolving = SubmissionPlanner({"local": LIMITS}, Inventory(), manifests=Manifests(), resource_limits=limits)
    four_gpus = {"gpu_count": 4}

    batch = resolving.plan(command(backend="aws_batch", resources=four_gpus), LeRobotRecipe.gr00t(), "job-1")
    local = resolving.plan(command(resources=four_gpus | {"vcpu": 8}), LeRobotRecipe.gr00t(), "job-2")

    assert batch.resources == ComputeResources(gpu_count=4, vcpu=46, memory_mib=360000)
    assert local.resources == ComputeResources(gpu_count=4, vcpu=8, memory_mib=100000)


def test_a_refused_resource_request_never_reaches_a_spec() -> None:
    limits = {"local": ResourceLimits(defaults={1: Shape(vcpu=16, memory_mib=120000)})}
    resolving = SubmissionPlanner({"local": LIMITS}, Inventory(), manifests=Manifests(), resource_limits=limits)

    with pytest.raises(PreflightError, match="gpu_count 2"):
        resolving.plan(command(resources={"gpu_count": 2}), LeRobotRecipe.gr00t(), "job-1")


def test_the_plan_refuses_memory_that_active_jobs_already_hold() -> None:
    host = Shape(vcpu=32, memory_mib=100000)
    limits = {"local": ResourceLimits(defaults={1: host}, maximum=host)}
    resolving = SubmissionPlanner({"local": LIMITS}, Inventory(), manifests=Manifests(), resource_limits=limits)

    held = (MemoryHold("job-0", JobState.RUNNING, 1),)

    with pytest.raises(PreflightError, match=r"active jobs hold 1 .*: job-0 RUNNING 1$"):
        resolving.plan(command(), LeRobotRecipe.gr00t(), "job-1", held=held)


def tracking_planner() -> SubmissionPlanner:
    return SubmissionPlanner({"local": LIMITS, "aws_batch": LIMITS}, Inventory(), manifests=Manifests())


def test_a_tracked_job_tracks_to_its_local_store_under_a_per_job_run_name() -> None:
    request = command(backend="aws_batch", tracking={"project": "labs", "run_name": "parity"})

    spec = tracking_planner().plan(request, LeRobotRecipe.gr00t(), "job-1")

    assert spec.tracking == JobTracking(project="labs", run_name="parity-job-1")


def test_an_untracked_job_gets_no_tracking() -> None:
    spec = tracking_planner().plan(command(), LeRobotRecipe.gr00t(), "job-1")

    assert spec.tracking is None


def test_a_request_cannot_choose_its_own_destination() -> None:
    with pytest.raises(ValueError, match="destination"):
        command(tracking={"project": "labs", "destination": {"space_id": "someone/else"}})


@pytest.mark.parametrize("project", ["my.model", "registry-labs"])
def test_a_tracking_project_trackio_would_refuse_or_rename_is_refused_at_submission(project: str) -> None:
    with pytest.raises(ValueError, match="tracking project"):
        command(tracking={"project": project})


def test_the_trackio_run_is_named_after_the_recipe_and_unique_to_the_job() -> None:
    request = command(recipe_id="pi05", hyperparams=LeRobotRecipe.pi05().default_hyperparams, tracking={"project": "x"})
    manifests = Manifests()
    manifests.read = lambda uri: ManifestedDataset(MANIFEST_DIGEST, MANIFEST_CONTRACT, INTERFACE_DIGEST, "pi05")

    spec = planner(manifests=manifests).plan(request, LeRobotRecipe.pi05(), "job-7")

    assert spec.tracking is not None
    assert spec.tracking.run_name == "pi05-job-7"

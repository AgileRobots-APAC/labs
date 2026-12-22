from __future__ import annotations

import ast
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml
from pipeline_artifacts.manifest import CHECKPOINT_COMPLETE_MARKER

from training.adapters.presets import read_preset
from training.aws_setup import SetupValuesError, deployment_config, render_policies, service_profile
from training.config import TrainingConfig
from training.domain.models import CHECKPOINT_COMPLETE
from training.recipes.lerobot import LEROBOT_TRAINER_VERSION
from training.recipes.registry import build_recipes

ROOT = Path(__file__).parents[1]
SOURCE = ROOT / "src" / "training"
DEPLOYMENT = ROOT.parents[2] / "deployments" / "fr3_duo_example"
_ENV_READ = re.compile(
    r"""(?:getenv|environ\.get|environment\.get|environ\[|_env_path)\(?\s*["']([A-Z][A-Z0-9_]*)["']"""
)
_ENV_EXAMPLE_NAME = re.compile(r"^#?\s*(?:export\s+)?([A-Z][A-Z0-9_]*)=", re.MULTILINE)
_DOCUMENTED_NAME = re.compile(r"\b((?:TRAINING|LABS)_[A-Z0-9_]*[A-Z0-9])\b")
_MARKDOWN_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
# Set by the trainer backends inside the training container, never by an operator
_CONTAINER_ONLY = frozenset(
    {"LABS_LAUNCH_REF", "LABS_LAUNCH_SHA256", "LABS_DATASET_REF", "LABS_BASE_MODEL_REF", "LABS_PRIVATE_RUN_REF"}
)
# Fixed by the deployment compose file or baked into the image, so an operator value would only be ignored
_COMPOSE_FIXED = frozenset({"TRAINING_DATA_DIR", "TRAINING_ARTIFACTS_ROOT", "TRAINING_OPERATOR_TOKEN_FILE"})
_IMAGE_FIXED = frozenset({"SERVICE_SHA"})
# Read by the host CLI only
_CLI_ONLY = frozenset({"TRAINING_URL"})


def _names_read_in(paths: list[Path]) -> set[str]:
    return {name for path in paths for name in _ENV_READ.findall(path.read_text())}


def _service_names() -> set[str]:
    service_sources = [path for path in SOURCE.rglob("*.py") if "trainer" not in path.parts]
    return _names_read_in(service_sources) - _CONTAINER_ONLY


def _compose_environment() -> set[str]:
    compose = yaml.safe_load((DEPLOYMENT / "docker-compose.yml").read_text())
    shared = set(compose["x-app-environment"])
    return set(compose["services"]["training"]["environment"]) - shared


def _env_example_names(*paths: Path) -> set[str]:
    paths = paths or (ROOT / ".env.example", DEPLOYMENT / ".env.example")
    return {name for path in paths for name in _ENV_EXAMPLE_NAME.findall(path.read_text())}


def test_the_deployment_sets_exactly_the_variables_the_service_reads() -> None:
    assert _service_names() - _CLI_ONLY - _IMAGE_FIXED == _compose_environment()


def test_every_operator_variable_is_documented_in_env_example() -> None:
    missing = _service_names() - _COMPOSE_FIXED - _IMAGE_FIXED - _env_example_names()

    assert not missing, f".env.example does not document {sorted(missing)}"


def test_deployment_env_example_never_sets_a_container_path() -> None:
    assert not (_env_example_names(DEPLOYMENT / ".env.example") & (_COMPOSE_FIXED | _IMAGE_FIXED | _CONTAINER_ONLY))


def test_trainer_container_reads_only_backend_provided_variables() -> None:
    trainer_names = _names_read_in(list((SOURCE / "trainer").rglob("*.py")))

    assert trainer_names <= _CONTAINER_ONLY


def _uncomment_aws_batch(document: str) -> str:
    head, marker, block = document.partition("    # aws_batch:")
    return head + marker.replace("# ", "") + re.sub(r"^    # ?", "    ", block, flags=re.MULTILINE)


@pytest.mark.parametrize("with_aws_batch", [False, True], ids=["as-shipped", "aws-batch-uncommented"])
def test_deployment_config_validates(with_aws_batch: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TRAINING_DATASETS_ROOT", "/data/datasets/lerobot")
    monkeypatch.setenv("TRAINING_ARTIFACTS_ROOT", "/data/checkpoints")
    document = (DEPLOYMENT / "config_training.yml").read_text()
    path = tmp_path / "config_training.yml"
    path.write_text(_uncomment_aws_batch(document) if with_aws_batch else document)

    config = TrainingConfig.from_yaml(path)

    assert (config.backends.aws_batch is not None) is with_aws_batch


def _documents() -> list[Path]:
    return [path for path in ROOT.rglob("*.md") if not {".venv", "archive"} & set(path.parts)]


def _known_names() -> set[str]:
    # IAM templates count because their placeholders are documented substitution names
    sources = [
        *(ROOT / "scripts").glob("*.sh"),
        *(DEPLOYMENT / "scripts").glob("*.sh"),
        DEPLOYMENT / "Taskfile.yml",
        ROOT / "entrypoint.sh",
        *(ROOT / "iam").glob("*.json"),
    ]
    script_names = {name for path in sources for name in _DOCUMENTED_NAME.findall(path.read_text())}
    return _names_read_in(list(SOURCE.rglob("*.py"))) | _compose_environment() | _env_example_names() | script_names


@pytest.mark.parametrize("document", _documents(), ids=lambda path: str(path.relative_to(ROOT)))
def test_documents_name_only_variables_that_exist(document: Path) -> None:
    unknown = set(_DOCUMENTED_NAME.findall(document.read_text())) - _known_names()

    assert not unknown, f"{document.name} names variables nothing reads: {sorted(unknown)}"


@pytest.mark.parametrize("document", _documents(), ids=lambda path: str(path.relative_to(ROOT)))
def test_relative_markdown_links_resolve(document: Path) -> None:
    targets = [target.split("#", 1)[0] for target in _MARKDOWN_LINK.findall(document.read_text())]
    relative = [target for target in targets if target and "://" not in target and not target.startswith("mailto:")]

    broken = [target for target in relative if not (document.parent / target).exists()]

    assert not broken, f"{document.name} links to missing {broken}"


@pytest.mark.parametrize("example", sorted((ROOT / "examples").glob("*.json")), ids=lambda path: path.name)
def test_example_validates_as_compact_request_and_recipe_hyperparameters(example: Path) -> None:
    request = read_preset(example).request
    recipe = build_recipes()[request.recipe_id]

    assert example.name.startswith(f"{request.recipe_id}-")

    recipe.hyperparameter_model.model_validate(recipe.default_hyperparams | request.hyperparams)


def test_the_recorded_trainer_version_is_the_lerobot_the_sidecar_lock_pins() -> None:
    package, _, version = LEROBOT_TRAINER_VERSION.partition("==")
    lock = tomllib.loads((ROOT.parent / "lerobot" / "uv.lock").read_text())

    assert {entry["version"] for entry in lock["package"] if entry["name"] == package} == {version}


def test_the_trainer_image_installs_its_trainer_only_from_the_sidecar_lock() -> None:
    dockerfile = (ROOT / "lerobot-training.dockerfile").read_text()

    assert "--group trainer" in dockerfile
    assert "pip install" not in dockerfile


def test_every_lerobot_recipe_id_is_an_inference_policy_type() -> None:
    # published outputs land under <recipe_id>/ and a manifest's policy_family is the recipe id, while
    # inference lists and loads them as <policy_type>/; parsed, since inference's deps are not installed here
    registry = ast.parse((ROOT.parent / "inference" / "src" / "policies" / "registry.py").read_text())
    [policy_types] = [
        ast.literal_eval(node.value)
        for node in registry.body
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "LEROBOT_POLICY_TYPES"
    ]
    recipes = build_recipes()

    assert {recipe_id for recipe_id, recipe in recipes.items() if recipe.trainer_version} <= set(policy_types)


def test_the_domain_checkpoint_marker_is_the_shared_one() -> None:
    # the domain may not import pipeline_artifacts, so it keeps its own copy of the name
    assert CHECKPOINT_COMPLETE == CHECKPOINT_COMPLETE_MARKER


def test_a_values_file_with_every_example_key_filled_renders_the_whole_aws_setup() -> None:
    values = dict.fromkeys(_env_example_names(ROOT / ".env.example"), "x")
    templates = {path.name: path.read_text() for path in (ROOT / "iam").glob("*.json")}

    rendered = render_policies(templates, values)
    deployment_config(values)
    service_profile(values)

    assert set(rendered) == set(templates)


def _sourced(text: str, tmp_path: Path) -> dict[str, str]:
    path = tmp_path / ".env"
    path.write_text(text)
    bash = shutil.which("bash")
    assert bash is not None
    result = subprocess.run(
        [bash, "-c", 'set -euo pipefail; source "$1"; env -0', "bash", str(path)],
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    )
    return dict(entry.split("=", 1) for entry in result.stdout.split("\0") if entry)


def test_an_env_example_uncommented_but_unedited_sources_and_is_refused_by_name(tmp_path: Path) -> None:
    unedited = re.sub(r"^# (export )", r"\1", (ROOT / ".env.example").read_text(), flags=re.MULTILINE)

    values = _sourced(unedited, tmp_path)

    with pytest.raises(SetupValuesError) as error:
        deployment_config(values)
    assert {"AWS_ACCOUNT_ID", "DATASET_BUCKET", "TRAINING_AWS_BATCH_JOB_QUEUE"} <= set(error.value.names)

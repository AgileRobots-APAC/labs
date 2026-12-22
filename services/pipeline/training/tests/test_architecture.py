from __future__ import annotations

import ast
import shutil
import subprocess
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "src" / "training"


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_wheel_exposes_one_training_namespace() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())

    assert pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/training"]


def test_wheel_contains_service_and_cli(tmp_path) -> None:
    output_dir = tmp_path / "dist"
    uv = shutil.which("uv")
    assert uv is not None
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(output_dir)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    [wheel] = output_dir.glob("*.whl")

    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())

    assert "training/cli/__init__.py" in names
    assert "training/cli/entrypoint.py" in names
    assert "training/bootstrap.py" in names
    assert "training/application/orchestrator.py" in names
    assert "training/adapters/json_repository.py" in names
    assert "training/api/composition.py" not in names


def test_application_policy_imports_only_domain_and_application_layers() -> None:
    application = PACKAGE / "application"
    assert application.is_dir()

    forbidden = (
        "training.adapters",
        "training.api",
        "training.bootstrap",
        "training.cli",
        "training.config",
        "training.recipes",
        "training.trainer",
        "pipeline_artifacts.dataset_reader",
        "pipeline_artifacts.hub",
        "pipeline_artifacts.registry",
        "pipeline_artifacts.resolvers",
        "pipeline_artifacts.s3",
        "boto3",
        "botocore",
        "docker",
        "fastapi",
        "httpx",
        "os",
        "pathlib",
        "subprocess",
        "threading",
        "uvicorn",
        "yaml",
    )
    violations = {
        str(path.relative_to(ROOT)): sorted(module for module in imported_modules(path) if module.startswith(forbidden))
        for path in application.rglob("*.py")
    }

    assert not {path: modules for path, modules in violations.items() if modules}


def test_ports_depend_on_no_application_policy() -> None:
    ports = PACKAGE / "application" / "ports.py"
    policy_imports = sorted(
        module
        for module in imported_modules(ports)
        if module.startswith("training.") and module not in {"training.domain.models", "training.application.errors"}
    )

    assert policy_imports == []


def test_trainer_policy_has_no_environment_or_concrete_adapter_dependencies() -> None:
    policies = [
        PACKAGE / "trainer" / name for name in ("gpu_memory.py", "policy.py", "runner.py", "trainer_version.py")
    ]
    forbidden_roots = {"os", "pathlib", "subprocess", "threading", "time"}
    forbidden_modules = {"training.trainer.checkpoints", "training.trainer.runtime"}
    violations = {
        str(path.relative_to(ROOT)): sorted(
            module
            for module in imported_modules(path)
            if module.split(".", 1)[0] in forbidden_roots or module in forbidden_modules
        )
        for path in policies
    }

    assert all(path.is_file() for path in policies)
    assert not {path: modules for path, modules in violations.items() if modules}


def test_container_entrypoint_is_only_an_executable_shell() -> None:
    entrypoint = PACKAGE / "container_entrypoint.py"
    tree = ast.parse(entrypoint.read_text(), filename=str(entrypoint))

    assert imported_modules(entrypoint) == {"__future__", "logging", "training.trainer.runtime"}
    assert not [node for node in tree.body if isinstance(node, ast.ClassDef | ast.FunctionDef)]


def test_the_launch_document_shared_by_service_and_trainer_depends_only_on_the_domain() -> None:
    allowed = {"__future__", "hashlib", "typing", "pydantic", "training.domain.models"}

    assert imported_modules(PACKAGE / "launch_document.py") <= allowed


def test_domain_has_no_outward_dependencies() -> None:
    domain = PACKAGE / "domain"
    assert domain.is_dir()

    allowed_roots = {"__future__", "datetime", "enum", "re", "typing", "pydantic", "models", "trackio_project"}
    violations = {
        str(path.relative_to(ROOT)): sorted(
            module for module in imported_modules(path) if module.split(".", 1)[0] not in allowed_roots
        )
        for path in domain.rglob("*.py")
    }

    assert not {path: modules for path, modules in violations.items() if modules}


def test_http_adapter_does_not_import_concrete_adapters() -> None:
    api = PACKAGE / "api"
    assert api.is_dir()

    violations = {
        str(path.relative_to(ROOT)): sorted(
            module for module in imported_modules(path) if module.startswith("training.adapters")
        )
        for path in api.rglob("*.py")
    }

    assert not {path: modules for path, modules in violations.items() if modules}


def test_io_adapters_do_not_depend_on_outer_composition_or_trainer_layers() -> None:
    adapters = PACKAGE / "adapters"
    forbidden = ("training.api", "training.bootstrap", "training.recipes", "training.trainer")
    violations = {
        str(path.relative_to(ROOT)): sorted(module for module in imported_modules(path) if module.startswith(forbidden))
        for path in adapters.rglob("*.py")
    }

    assert not {path: modules for path, modules in violations.items() if modules}


def test_recipes_depend_only_on_domain_and_application_contracts() -> None:
    recipes = PACKAGE / "recipes"
    forbidden = ("training.adapters", "training.api", "training.bootstrap", "training.trainer")
    violations = {
        str(path.relative_to(ROOT)): sorted(module for module in imported_modules(path) if module.startswith(forbidden))
        for path in recipes.rglob("*.py")
    }

    assert not {path: modules for path, modules in violations.items() if modules}


def test_trainer_side_does_not_depend_on_service_adapters_or_frameworks() -> None:
    trainer = PACKAGE / "trainer"
    forbidden = ("training.adapters", "training.api", "training.application", "training.bootstrap", "fastapi", "httpx")
    violations = {
        str(path.relative_to(ROOT)): sorted(module for module in imported_modules(path) if module.startswith(forbidden))
        for path in trainer.rglob("*.py")
    }

    assert not {path: modules for path, modules in violations.items() if modules}


def test_only_the_service_composition_root_reads_the_deployment_config() -> None:
    importers = {
        str(path.relative_to(ROOT))
        for path in PACKAGE.rglob("*.py")
        if path != PACKAGE / "config.py" and "training.config" in imported_modules(path)
    }

    assert importers == {"src/training/bootstrap.py"}


def test_only_composition_roots_import_concrete_adapters() -> None:
    composition_roots = {PACKAGE / "bootstrap.py", PACKAGE / "cli" / "entrypoint.py"}
    violations: dict[str, list[str]] = {}
    for path in PACKAGE.rglob("*.py"):
        if "adapters" in path.parts or path in composition_roots:
            continue
        adapter_imports = sorted(module for module in imported_modules(path) if module.startswith("training.adapters"))
        if adapter_imports:
            violations[str(path.relative_to(ROOT))] = adapter_imports

    assert not violations


def test_cli_policy_does_not_import_network_adapters_or_composition_roots() -> None:
    cli = PACKAGE / "cli" / "__init__.py"
    forbidden = {"httpx", "training.adapters.local_doctor", "training.bootstrap"}

    assert not (imported_modules(cli) & forbidden)


def test_the_cli_entrypoint_does_not_import_the_service_stack() -> None:
    # The CLI is an HTTP client; the service composition root pulls boto3, fastapi and every adapter
    forbidden = ("training.bootstrap", "training.api", "fastapi", "uvicorn", "boto3")

    imported = imported_modules(PACKAGE / "cli" / "entrypoint.py")

    assert not sorted(module for module in imported if module.startswith(forbidden))


def test_the_aws_setup_tool_and_the_service_never_import_each_other() -> None:
    # A one-time operator tool: the service must run without it, and it must render without the service stack
    setup = PACKAGE / "aws_setup.py"
    importers = sorted(
        str(path.relative_to(ROOT))
        for path in PACKAGE.rglob("*.py")
        if path != setup and "training.aws_setup" in imported_targets(path)
    )

    assert importers == []
    assert not sorted(module for module in imported_modules(setup) if module.startswith("training"))


# Environment-bound libraries and threads stay in adapter shells so everything else runs under plain unit tests
IO_LIBRARIES = (
    "boto3",
    "botocore",
    "httpx",
    "pyarrow",
    "shutil",
    "socket",
    "sqlite3",
    "subprocess",
    "threading",
    "urllib",
)
IO_SHELLS = (
    PACKAGE / "adapters",
    PACKAGE / "bootstrap.py",
    PACKAGE / "cli" / "client.py",
    PACKAGE / "cli" / "entrypoint.py",
    PACKAGE / "trainer" / "checkpoints.py",
    PACKAGE / "trainer" / "runtime.py",
    PACKAGE / "trainer" / "tracking_store.py",
)


def test_io_libraries_are_imported_only_by_adapter_shells() -> None:
    violations = {
        str(path.relative_to(ROOT)): sorted(
            module for module in imported_modules(path) if module.split(".", 1)[0] in IO_LIBRARIES
        )
        for path in PACKAGE.rglob("*.py")
        if not any(path == shell or shell in path.parents for shell in IO_SHELLS)
    }

    assert not {path: modules for path, modules in violations.items() if modules}


def module_name(path: Path) -> str:
    parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def import_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    cycles: list[list[str]] = []
    state: dict[str, str] = {}
    stack: list[str] = []

    def visit(module: str) -> None:
        state[module] = "open"
        stack.append(module)
        for target in sorted(graph[module]):
            if state.get(target) == "open":
                cycles.append([*stack[stack.index(target) :], target])
            elif target not in state:
                visit(target)
        stack.pop()
        state[module] = "done"

    for module in sorted(graph):
        if module not in state:
            visit(module)
    return cycles


def test_import_cycle_detection_reports_the_loop() -> None:
    assert import_cycles({"a": {"b"}, "b": {"c"}, "c": {"a"}, "d": set()}) == [["a", "b", "c", "a"]]


def imported_targets(path: Path) -> set[str]:
    """Imported modules, with `from package import submodule` resolved to the submodule."""
    tree = ast.parse(path.read_text(), filename=str(path))
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            targets.add(node.module)
            targets.update(f"{node.module}.{alias.name}" for alias in node.names)
    return targets


def test_training_modules_have_no_import_cycles() -> None:
    modules = {module_name(path): path for path in PACKAGE.rglob("*.py")}
    graph = {
        name: {target for target in imported_targets(path) if target in modules and target != name}
        for name, path in modules.items()
    }

    assert import_cycles(graph) == []

"""Import direction inside the sidecar: family loaders sit below the loader registry that composes them."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "src"
FAMILY_LOADERS = ("gr00t_policy", "molmoact2_policy")
# the registry imports every family, so a family importing it back is a cycle
COMPOSING_MODULES = {"policy_loaders", "policy_wrapper", "server"}


def _imported_modules(module: str) -> set[str]:
    tree = ast.parse((SRC / f"{module}.py").read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".")[0])
    return imported


@pytest.mark.parametrize("family", FAMILY_LOADERS)
def test_a_family_loader_never_imports_the_modules_that_compose_it(family: str) -> None:
    assert _imported_modules(family).isdisjoint(COMPOSING_MODULES)


def test_the_loader_registry_never_imports_the_session_or_transport_layer() -> None:
    assert _imported_modules("policy_loaders").isdisjoint({"policy_wrapper", "server"})


def test_the_loaded_policy_value_is_a_leaf_both_layers_can_import() -> None:
    sidecar_modules = {path.stem for path in SRC.glob("*.py")} | {"configs"}

    assert _imported_modules("loaded_policy").isdisjoint(sidecar_modules)


@pytest.mark.parametrize("module", ["gr00t_base_config", "molmoact2_base_config"])
def test_a_base_config_check_stays_free_of_the_policy_framework(module: str) -> None:
    # unit-testable without the slow torch + lerobot import its family loader pays
    assert _imported_modules(module).isdisjoint({"lerobot", "torch", "transformers"})


def test_the_heap_policy_is_a_leaf_free_of_the_sidecar_and_its_frameworks() -> None:
    sidecar_modules = {path.stem for path in SRC.glob("*.py")} | {"configs"}

    assert _imported_modules("heap").isdisjoint(sidecar_modules | {"torch", "lerobot", "grpc"})

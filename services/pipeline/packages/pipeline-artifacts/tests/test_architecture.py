from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).parents[1] / "src" / "pipeline_artifacts"
# Imported by service policy and the trainer's launch check, so it must load without the heavy IO stacks
PURE_CORE = ("dataset_structure", "manifest", "manifest_verification", "refs")
IO_LIBRARIES = {"boto3", "botocore", "huggingface_hub", "pyarrow"}


def imported_modules(module: str) -> set[str]:
    tree = ast.parse((PACKAGE / f"{module}.py").read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    return imported


def reachable_imports(module: str) -> set[str]:
    """Every module imported from `module`, following imports within this package"""
    seen: set[str] = set()
    pending = [module]
    while pending:
        for imported in imported_modules(pending.pop()):
            if imported in seen:
                continue
            seen.add(imported)
            package, _, name = imported.partition(".")
            if package == "pipeline_artifacts" and name:
                pending.append(name)
    return seen


def test_the_pure_core_never_reaches_an_io_library() -> None:
    violations = {
        module: sorted(name for name in reachable_imports(module) if name.split(".", 1)[0] in IO_LIBRARIES)
        for module in PURE_CORE
    }

    assert not {module: names for module, names in violations.items() if names}

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "src"
FAMILY_LIBRARIES = {
    "lerobot": {"lerobot", "torch", "torchvision", "av"},
}
APPLICATION = {"main", "services", "import_dataset"}
# the model-free core every image ships, so it may import neither family's packages nor its writers
CORE_FORBIDDEN = APPLICATION | {"lerobot_conversion"} | set().union(*FAMILY_LIBRARIES.values())
FORBIDDEN_IMPORTS = {
    "models": CORE_FORBIDDEN,
    "episode_extraction": CORE_FORBIDDEN,
    "lerobot_conversion": APPLICATION,
    # policy over decoded datasets; parquet and video decoding stay in their readers
    "services": {"pyarrow", "av"},
}


def _imported_roots(path: Path) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            roots.add(node.module.split(".")[0])
    return roots


@pytest.mark.parametrize("package", sorted(FORBIDDEN_IMPORTS))
def test_a_package_imports_nothing_outside_its_layer(package: str) -> None:
    violations = {
        str(path.relative_to(SRC)): sorted(_imported_roots(path) & FORBIDDEN_IMPORTS[package])
        for path in sorted((SRC / package).rglob("*.py"))
    }

    assert {path: roots for path, roots in violations.items() if roots} == {}

import ast
import sys
from pathlib import Path

PACKAGE = Path(__file__).parents[1] / "src" / "pipeline_configs"
# Imported by every pipeline service and training sidecar, so it stays free of ROS, IO SDKs and service code
ALLOWED_THIRD_PARTY = {"numpy", "pydantic", "pydantic_yaml", "pipeline_configs"}


def foreign_imports(source: str) -> set[str]:
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module)
    allowed = ALLOWED_THIRD_PARTY | sys.stdlib_module_names
    return {name for name in imported if name.split(".", 1)[0] not in allowed}


def test_foreign_imports_flags_a_service_or_ros_module() -> None:
    source = "import rclpy\nfrom services.inference_engine import X\nfrom pydantic import BaseModel\nimport json\n"

    assert foreign_imports(source) == {"rclpy", "services.inference_engine"}


def test_the_package_imports_only_the_stdlib_and_its_declared_dependencies() -> None:
    violations = {
        path.name: sorted(names) for path in PACKAGE.glob("*.py") if (names := foreign_imports(path.read_text()))
    }

    assert not violations

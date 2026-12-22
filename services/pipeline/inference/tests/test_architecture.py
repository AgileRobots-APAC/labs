import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SRC = ROOT / "src"
# Runtime-only: the engine still types against ros2.node.EngineNode until a sim backend defines the port
HIGH_LEVEL_PACKAGES = ("adapters", "models", "policies", "services", "state_machine")
ROS_MODULES = ("rclpy", "cv_bridge", "ros2.node", "ros2.coordinator_client", "helpers.rclpy_guard")
# Adapter-side helpers unit-tested without a ROS install
ROS_FREE_MODULES = (
    "ros2/callback_isolation.py",
    "ros2/fixed_layout_decode.py",
    "ros2/joint_state_decode.py",
    "handlers/disabled.py",
)


def is_ros(module: str) -> bool:
    top = module.split(".", maxsplit=1)[0]
    return top.endswith(("_msgs", "_srvs")) or any(module == m or module.startswith(f"{m}.") for m in ROS_MODULES)


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def runtime_imported_modules(source: str) -> set[str]:
    modules: set[str] = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.If) and _is_type_checking_guard(node):
            for child in node.orelse:
                visit(child)
            return
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(ast.parse(source))
    return modules


@pytest.mark.parametrize("package", HIGH_LEVEL_PACKAGES)
def test_high_level_package_runs_without_ros(package: str) -> None:
    violations = {
        str(path.relative_to(ROOT)): sorted(m for m in runtime_imported_modules(path.read_text()) if is_ros(m))
        for path in (SRC / package).rglob("*.py")
    }

    assert not {path: modules for path, modules in violations.items() if modules}


@pytest.mark.parametrize("module", ROS_FREE_MODULES)
def test_ros_free_helper_imports_no_ros(module: str) -> None:
    assert not [m for m in runtime_imported_modules((SRC / module).read_text()) if is_ros(m)]


def test_runtime_imports_skip_type_checking_blocks() -> None:
    source = """
import typing
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ros2.node import EngineNode
if typing.TYPE_CHECKING:
    import rclpy
else:
    import numpy
def f():
    import sensor_msgs.msg
"""

    assert runtime_imported_modules(source) == {"typing", "numpy", "sensor_msgs.msg"}


@pytest.mark.parametrize(
    ("module", "expected"),
    [
        ("rclpy.node", True),
        ("sensor_msgs.msg", True),
        ("std_srvs.srv", True),
        ("ros2.node", True),
        ("ros2.joint_state_decode", False),
        ("rclpyish", False),
    ],
)
def test_ros_classifier(module: str, expected: bool) -> None:
    assert is_ros(module) is expected

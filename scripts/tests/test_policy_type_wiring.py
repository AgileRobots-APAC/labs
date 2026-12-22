"""The engine routes to the LeRobot sidecar exactly the types it serves, each contract mounted."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
PIPELINE = ROOT / "services" / "pipeline"
DEPLOYMENT = ROOT / "deployments" / "fr3_duo_example"


def _tuple_constant(path: Path, name: str) -> tuple[str, ...]:
    """A module-level tuple literal, parsed since the services' dependencies are not installed here."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        elif isinstance(node, ast.Assign):
            target, value = node.targets[0], node.value
        else:
            continue
        if getattr(target, "id", None) == name:
            return tuple(ast.literal_eval(value))
    raise LookupError(f"{name} not found in {path}")


ROUTED = _tuple_constant(
    PIPELINE / "inference" / "src" / "policies" / "registry.py", "LEROBOT_POLICY_TYPES"
)
SERVED = _tuple_constant(
    PIPELINE / "lerobot" / "src" / "server.py", "_SERVED_POLICY_TYPES"
)


def test_the_engine_routes_to_the_sidecar_exactly_the_types_it_serves() -> None:
    assert set(ROUTED) == set(SERVED)


@pytest.mark.parametrize("policy_type", SERVED)
def test_the_deployment_ships_and_mounts_each_served_contract(policy_type: str) -> None:
    contract = f"config_contract_{policy_type}.yml"
    compose = (DEPLOYMENT / "docker-compose.yml").read_text()

    assert (DEPLOYMENT / contract).is_file()
    # once for the engine, once for the sidecar, which loads every served contract at boot
    assert compose.count(f"./{contract}:/workspace/{contract}:ro") == 2


@pytest.mark.parametrize("policy_type", SERVED)
def test_the_standalone_sidecar_mounts_each_served_contract(policy_type: str) -> None:
    contract = f"config_contract_{policy_type}.yml"

    assert (
        f"./{contract}:/workspace/{contract}:ro"
        in (PIPELINE / "lerobot" / "docker-compose.yml").read_text()
    )

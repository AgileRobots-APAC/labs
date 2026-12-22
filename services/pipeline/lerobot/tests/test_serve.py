"""serve() wiring: the gRPC server is built, bound, and started; signal handlers installed.

Mocks the gRPC and config seams so serve() returns without blocking or importing torch/lerobot.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

import server


def test_serve_starts_grpc_server() -> None:
    """serve() preflights every served contract, adds the servicer, binds, and starts before waiting."""
    grpc_server = MagicMock()
    calls: list[str] = []
    grpc_server.add_insecure_port.side_effect = lambda *a, **k: calls.append("bind")
    grpc_server.start.side_effect = lambda *a, **k: calls.append("start")
    grpc_server.wait_for_termination.side_effect = lambda *a, **k: calls.append("wait")

    with (
        patch.object(
            server,
            "load_lerobot_config",
            return_value=MagicMock(grpc_endpoint="127.0.0.1:50252"),
        ),
        patch.object(server, "load_policy_contract") as load_contract,
        patch.object(server.grpc, "server", return_value=grpc_server),
        patch.object(server.inference_pb2_grpc, "add_PolicyServiceServicer_to_server"),
        patch.object(server, "PolicyServicer"),
        patch.object(server.signal, "signal"),  # don't mutate the test process's handlers
    ):
        server.serve()

    assert calls == ["bind", "start", "wait"]
    assert [call.args[0] for call in load_contract.call_args_list] == [
        "/workspace/config_contract_gr00t.yml",
        "/workspace/config_contract_pi05.yml",
        "/workspace/config_contract_molmoact2.yml",
    ]


def test_serve_aborts_before_binding_when_a_contract_is_missing() -> None:
    """An unmountable contract fails at boot rather than at the first Load, so no port is ever bound."""
    with (
        patch.object(
            server,
            "load_lerobot_config",
            return_value=MagicMock(grpc_endpoint="127.0.0.1:50252"),
        ),
        patch.object(
            server,
            "load_policy_contract",
            side_effect=FileNotFoundError("config_contract_gr00t.yml"),
        ),
        patch.object(server.grpc, "server") as grpc_server_factory,
        patch.object(server.signal, "signal"),
        pytest.raises(FileNotFoundError),
    ):
        server.serve()

    grpc_server_factory.assert_not_called()

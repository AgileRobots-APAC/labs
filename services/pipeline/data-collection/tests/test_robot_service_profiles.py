from collections.abc import Callable, Iterator
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pipeline_configs.station import StationConfig
from std_msgs.msg import String
from std_srvs.srv import Trigger

from services.franka_robot import FrankaRobotService
from services.robot import BaseRobotService

REPO_ROOT = Path(__file__).resolve().parents[4]


def make_station(*devices: tuple[str, str]) -> StationConfig:
    return StationConfig.model_validate(
        {
            "metadata": {"station_id": "test"},
            "embodiment": {
                "teleop_robots": [
                    {
                        "id": f"device_{index}",
                        "type": "TELEOP_ROBOT",
                        "config": {
                            "namespace": namespace,
                            "ros_message_type": "sensor_msgs/JointState",
                            "leader_topic": "leader/joint_states",
                            "leader_device": "gello",
                            "follower_topic": "follower/joint_states",
                            "follower_device": device,
                        },
                    }
                    for index, (namespace, device) in enumerate(devices)
                ]
            },
        }
    )


@pytest.fixture
def ros_node(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    node = MagicMock()
    node.create_client.side_effect = lambda _srv_type, name: MagicMock(srv_name=name)

    def initialize(service: BaseRobotService) -> None:
        service.node = node

    monkeypatch.setattr(BaseRobotService, "_initialize_ros2", initialize)
    return node


@pytest.fixture
def service_factory(ros_node: MagicMock) -> Iterator[Callable[[StationConfig], FrankaRobotService]]:
    services: list[FrankaRobotService] = []

    def create(station: StationConfig) -> FrankaRobotService:
        service = FrankaRobotService(station)
        services.append(service)
        return service

    yield create
    for service in services:
        service.cleanup()


@pytest.mark.parametrize(
    ("deployment", "namespaces"),
    [("fr3_duo_example", ["left", "right"]), ("diana3_single_example", [""])],
)
def test_existing_deployments_keep_their_ros_contract(
    service_factory: Callable[[StationConfig], FrankaRobotService],
    ros_node: MagicMock,
    deployment: str,
    namespaces: list[str],
) -> None:
    station = StationConfig.from_yaml(str(REPO_ROOT / "deployments" / deployment / "config_station.yml"))
    service = service_factory(station)

    assert list(service.controller_coordinator_states) == namespaces
    expected_services = {
        f"/{namespace + '/' if namespace else ''}controller_coordinator/{action}"
        for namespace in namespaces
        for action in ("get_ready", "start_operating", "stop", "start_autorecovery")
    }
    assert {call.args[1] for call in ros_node.create_client.call_args_list} == expected_services
    assert ros_node.create_client.call_count == len(expected_services)
    assert {call.args[1] for call in ros_node.create_subscription.call_args_list} == {
        f"/{namespace + '/' if namespace else ''}controller_coordinator/state" for namespace in namespaces
    }


@pytest.mark.parametrize("model", ["fr3", "diana3", "diana7", "diana7g2"])
def test_registered_models_use_coordinator_services_and_state_updates(
    service_factory: Callable[[StationConfig], FrankaRobotService], ros_node: MagicMock, model: str
) -> None:
    service = service_factory(make_station(("/arm/", model), ("/arm/", "robotiq_2f_85")))
    assert ros_node.create_client.call_count == 4
    assert ros_node.create_subscription.call_count == 1

    on_state = ros_node.create_subscription.call_args.args[2]
    on_state(String(data="FOLLOWING"))
    assert service.controller_coordinator_states == {"arm": "FOLLOWING"}

    for client in service._controller_coordinator_clients["arm"].values():
        result: Future[Trigger.Response] = Future()
        result.set_result(Trigger.Response(success=True, message="ready"))
        client.call_async.return_value = result
    service.trigger_controller_coordinator("get_ready")
    ready_client = service._controller_coordinator_clients["arm"]["get_ready"]
    ready_client.call_async.assert_called_once()
    assert ready_client.srv_name == "/arm/controller_coordinator/get_ready"


@pytest.mark.parametrize("second_model", ["fr3", "diana3"])
def test_colliding_coordinators_fail_before_creating_clients(
    service_factory: Callable[[StationConfig], FrankaRobotService], ros_node: MagicMock, second_model: str
) -> None:
    with pytest.raises(ValueError, match="Multiple robot arms"):
        service_factory(make_station(("arm", "franka_fr3"), ("/arm/", second_model)))
    ros_node.create_client.assert_not_called()
    ros_node.create_subscription.assert_not_called()
    ros_node.destroy_node.assert_called_once()


def test_no_supported_arm_cannot_report_a_successful_transition(
    service_factory: Callable[[StationConfig], FrankaRobotService], ros_node: MagicMock
) -> None:
    service = service_factory(make_station(("", "unknown_arm"), ("", "robotiq_2f_85")))
    with pytest.raises(RuntimeError, match="No controller coordinators configured"):
        service.trigger_controller_coordinator("get_ready")
    ros_node.create_client.assert_not_called()

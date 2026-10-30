"""Construct launch actions without executing any process or ROS service."""
import importlib.util
from pathlib import Path

import pytest
from launch import LaunchContext
from launch.actions import ExecuteProcess, RegisterEventHandler, Shutdown
from launch.events.process import ProcessExited

PATH = Path(__file__).resolve().parents[1] / 'launch/follower.launch.py'
SPEC = importlib.util.spec_from_file_location('diana_follower_launch', PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def config():
    return MODULE.default_parameters | {
        'robot_type': 'diana3', 'namespace': 'arm', 'robot_ip': '127.0.0.1',
        'mock_hardware': True, 'activate_controller': False,
        'controller_names': ['joint_follower_controller'],
        'target_topic_name': 'follower/gello/joint_states',
    }


def test_wrong_model_does_not_construct_bringup():
    with pytest.raises(ValueError):
        MODULE.add_ros2_control_launch_config(config() | {'robot_type': 'diana7'})


def test_real_bringup_is_blocked_before_creating_any_launch_actions(monkeypatch):
    def unexpected_parameter_file(_):
        raise AssertionError('Real bringup reached parameter/action construction')
    monkeypatch.setattr(MODULE, 'create_ros2_control_parameter_file', unexpected_parameter_file)
    original_exists = Path.exists
    monkeypatch.setattr(Path, 'exists', lambda p: False if str(p).endswith(
        '/hardware_interface/lib/libhardware_interface.so') else original_exists(p))
    with pytest.raises(RuntimeError, match='ResourceManager artifacts are missing'):
        MODULE.add_ros2_control_launch_config(config() | {'mock_hardware': False})


def test_inactive_launch_does_not_add_service_calls(monkeypatch):
    monkeypatch.setattr(MODULE, 'create_ros2_control_parameter_file', lambda _: '/unused-test.yaml')
    actions = MODULE.add_ros2_control_launch_config(config())
    assert len(actions) == 2
    assert not any(isinstance(action, RegisterEventHandler) for action in actions)
    # The command spawner is inactive; the include is never executed by this test.
    assert any(
        getattr(part, 'text', '') == '--inactive'
        for argument in actions[1].cmd
        for part in (argument if isinstance(argument, list) else [argument])
    )


def test_failed_spawner_cannot_trigger_controller_activation(monkeypatch):
    monkeypatch.setattr(MODULE, 'create_ros2_control_parameter_file', lambda _: '/unused-test.yaml')
    actions = MODULE.add_ros2_control_launch_config(config() | {'activate_controller': True})
    handler = actions[-1].event_handler
    for returncode in (0, 1):
        event = ProcessExited(action=actions[1], name='unit-test-only', cmd=['not-executed'],
                              cwd=None, env={}, pid=1, returncode=returncode)
        result = handler.handle(event, LaunchContext())
        if returncode:
            assert len(result) == 1 and isinstance(result[0], Shutdown)
        else:
            assert any(isinstance(action, ExecuteProcess) for action in result)


def test_generated_parameters_preserve_topic_and_gains():
    import yaml
    cfg = config()
    path = Path(MODULE.create_ros2_control_parameter_file(cfg))
    try:
        params = yaml.safe_load(path.read_text())['/**']['joint_follower_controller']['ros__parameters']
        assert params['robot_type'] == 'diana3'
        assert params['target_joint_states_topic_name'] == cfg['target_topic_name']
        assert params['k_gains'] == cfg['k_gains']
        assert params['d_gains'] == cfg['d_gains']
    finally:
        path.unlink()


def test_verified_trajectory_limits_are_forwarded_without_defaults():
    import yaml
    cfg = config() | {'trajectory_limits_verified': True,
                      'target_velocity_limits': [0.1] * 7,
                      'target_acceleration_limits': [0.2] * 7}
    path = Path(MODULE.create_ros2_control_parameter_file(cfg))
    try:
        params = yaml.safe_load(path.read_text())['/**']['joint_follower_controller']['ros__parameters']
        for key in ('trajectory_limits_verified', 'target_velocity_limits', 'target_acceleration_limits'):
            assert params[key] == cfg[key]
    finally:
        path.unlink()
    path = Path(MODULE.create_ros2_control_parameter_file(config()))
    try:
        params = yaml.safe_load(path.read_text())['/**']['joint_follower_controller']['ros__parameters']
        assert params['trajectory_limits_verified'] is False
        assert 'target_velocity_limits' not in params
        assert 'target_acceleration_limits' not in params
    finally:
        path.unlink()

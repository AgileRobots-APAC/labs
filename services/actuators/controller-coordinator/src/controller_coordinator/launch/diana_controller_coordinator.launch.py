from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_robot_nodes(context):
    config_file = Path(LaunchConfiguration("config_file").perform(context))
    configs = yaml.safe_load(config_file.read_text(encoding="utf-8"))

    robots = {}
    for config in configs.values():
        namespace = config["namespace"].strip("/")
        if not namespace or namespace in robots:
            raise ValueError(f"Invalid or duplicate Diana namespace: {namespace!r}")
        robots[namespace] = config

    pairs = {
        namespace: config["paired_leader_namespace"].strip("/")
        for namespace, config in robots.items()
        if config.get("paired_leader_namespace")
    }
    leaders = set(pairs.values())

    if not leaders.issubset(robots) or leaders.intersection(pairs):
        raise ValueError("Each Diana follower must reference a configured leader")
    if len(leaders) != len(pairs):
        raise ValueError("Each Diana leader must belong to only one pair")

    nodes = []
    for namespace, config in robots.items():
        leader = pairs.get(namespace, "")
        nodes.append(
            Node(
                package="controller_coordinator",
                executable="controller_coordinator_node",
                namespace=namespace,
                parameters=[
                    {
                        "robot_family": "diana",
                        "robot_type": config["robot_type"],
                        "ready_controller": config["ready_controller"],
                        "operating_controller": config["operating_controller"],
                        "controller_manager_namespace": f"/{namespace}/controller_manager",
                        "monitor_rate_hz": 10.0,
                        "service_timeout_ms": 5000,
                        "paired_leader_namespace": leader,
                    }
                ],
                output="screen",
            )
        )

    return nodes


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "config_file",
                default_value="/workspace/config_controller_coordinator.yml",
                description="Absolute path to the Diana station coordinator YAML",
            ),
            OpaqueFunction(function=generate_robot_nodes),
        ]
    )

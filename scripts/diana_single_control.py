#!/usr/bin/env python3
"""Readiness checks, verified software stop, and a relay for the Diana single-arm deployment."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time


ARM_CONTROLLERS = ("gravity_compensation_controller", "joint_follower_controller")
RELAY_NODE = "diana_single_relay"
TARGET_TOPIC = "/follower/gello/joint_states"


def alignment_degrees(target, measured, robot_type):
    expected = [f"{robot_type}_joint{i}" for i in range(1, 8)]
    positions = []
    for message in (target, measured):
        if (len(message.name) != 7 or set(message.name) != set(expected)
                or len(message.position) != 7
                or not all(math.isfinite(value) for value in message.position)):
            raise RuntimeError("Expected seven finite joint positions with matching robot joint names")
        positions.append(dict(zip(message.name, message.position)))
    return [math.degrees(positions[0][name] - positions[1][name]) for name in expected]


def verify_released(controllers, interfaces) -> None:
    states = {controller.name: controller.state for controller in controllers}
    for name in ARM_CONTROLLERS:
        if states.get(name) != "inactive":
            raise RuntimeError(f"{name} must be inactive, got {states.get(name)!r}")
    effort = [interface for interface in interfaces if interface.name.endswith("/effort")]
    if len(effort) != 7 or any(interface.is_claimed for interface in interfaces):
        raise RuntimeError("Expected seven effort interfaces and no claimed command interfaces")


def check_images() -> None:
    sys.dont_write_bytecode = True
    from robot_run_profiles import resolve_profile

    profile = resolve_profile(os.environ.get("ROBOT_TYPE", ""), os.environ.get("ROS2_VERSION", ""))
    if profile["ROBOT_FAMILY"] != "diana":
        raise RuntimeError("This deployment requires a Diana robot profile")
    config = json.loads(subprocess.check_output(
        ["docker", "compose", "config", "--format", "json"], text=True
    ))
    for service in ("diana-robot", "diana-gello", "controller-coordinator"):
        image = config["services"][service]["image"]
        inspected = json.loads(subprocess.check_output(["docker", "image", "inspect", image], text=True))[0]
        env = dict(value.split("=", 1) for value in inspected["Config"].get("Env", []) if "=" in value)
        if env.get("ROS_DISTRO") != profile["ROS_DISTRO"]:
            raise RuntimeError(f"{image}: ROS_DISTRO must be {profile['ROS_DISTRO']}; rebuild this image first")
        if service == "diana-robot" and env.get("ROBOT_TYPE") != profile["ROBOT_TYPE"]:
            raise RuntimeError(f"{image}: ROBOT_TYPE must be {profile['ROBOT_TYPE']}; rebuild this image first")
    ids = subprocess.check_output(["docker", "ps", "-q"], text=True).split()
    if ids:
        containers = json.loads(subprocess.check_output(["docker", "inspect", *ids], text=True))
        domain = str(config["services"]["controller-coordinator"]["environment"]["ROS_DOMAIN_ID"])
        for container in containers:
            env = dict(value.split("=", 1) for value in container["Config"].get("Env", []) if "=" in value)
            distro = env.get("ROS_DISTRO")
            if env.get("ROS_DOMAIN_ID", "0") == domain and distro and distro != profile["ROS_DISTRO"]:
                raise RuntimeError(f"{container['Name']}: another ROS distribution is running on domain {domain}")
    print(f"Images verified: {profile['ROBOT_TYPE']} / {profile['ROS_DISTRO']}")


def ros_action(action: str) -> None:
    import rclpy
    from controller_manager_msgs.srv import ListControllers, ListHardwareComponents, ListHardwareInterfaces
    from diana_msgs.msg import DianaRobotState
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    rclpy.init()
    node = Node(RELAY_NODE if action == "relay" else "diana_single_" + action)
    clients = []
    subscriptions = []

    def call(name, service_type):
        client = node.create_client(service_type, name)
        clients.append(client)
        if not client.wait_for_service(timeout_sec=5):
            raise RuntimeError(f"Service unavailable: {name}")
        future = client.call_async(service_type.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=8)
        if not future.done() or future.result() is None:
            raise RuntimeError(f"Service response unavailable: {name}")
        return future.result()

    def stop():
        response = call("/controller_coordinator/stop", Trigger)
        if not response.success:
            raise RuntimeError(f"STOP rejected: {response.message}")
        controllers = call("/controller_manager/list_controllers", ListControllers).controller
        interfaces = call("/controller_manager/list_hardware_interfaces", ListHardwareInterfaces).command_interfaces
        verify_released(controllers, interfaces)
        print("Software STOP verified: arm controllers inactive; command interfaces unclaimed", flush=True)

    try:
        if action == "stop":
            stop()
            return

        if action == "relay":
            expected = [f"{os.environ.get('ROBOT_TYPE', 'diana3')}_joint{i}" for i in range(1, 8)]
            # Discover existing publishers before creating our own publisher.
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
            if node.count_publishers(TARGET_TOPIC):
                raise RuntimeError("Target publisher already exists; run task stop before task start")
            publisher = node.create_publisher(JointState, TARGET_TOPIC, 1)
            received = [None]
            started = time.monotonic()

            def forward(msg):
                stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
                age = node.get_clock().now().nanoseconds / 1e9 - stamp
                if (list(msg.name) != expected or len(msg.position) != 7
                        or not all(math.isfinite(value) for value in msg.position)
                        or not -0.05 <= age <= 0.5):
                    raise RuntimeError("Invalid or stale GELLO target; stopping the relay")
                received[0] = time.monotonic()
                publisher.publish(msg)

            subscriptions.append(node.create_subscription(
                JointState, "/leader/gello/joint_states", forward, qos_profile_sensor_data
            ))
            print("Relay active: leader -> follower; movement is not activated", flush=True)
            def terminate(_signum, _frame):
                raise KeyboardInterrupt

            signal.signal(signal.SIGTERM, terminate)
            try:
                while rclpy.ok():
                    rclpy.spin_once(node, timeout_sec=0.05)
                    if received[0] is None:
                        if time.monotonic() - started > 15:
                            raise RuntimeError("No GELLO targets received within 15 seconds")
                    elif time.monotonic() - received[0] > 0.5:
                        raise RuntimeError("GELLO target stream interrupted")
            finally:
                # Also stop explicitly when the relay exits; loss of a topic alone is not STOP.
                stop()
            return

        samples = {"state": None, "sdk_first": None, "sdk_last": None, "target_received": None,
                   "target": None, "robot": None, "sdk_advanced": None, "state_received": None}

        def robot_sample(msg):
            if samples["sdk_first"] is None:
                samples["sdk_first"] = msg.time
            if samples["sdk_last"] is not None and msg.time > samples["sdk_last"]:
                samples["sdk_advanced"] = time.monotonic()
            samples["sdk_last"] = msg.time
            samples["robot"] = msg

        def state_sample(msg):
            samples.update(state=msg.data, state_received=time.monotonic())

        def target_sample(msg):
            samples.update(target=msg, target_received=time.monotonic())

        subscriptions.append(node.create_subscription(
            String, "/controller_coordinator/state", state_sample, 10
        ))
        subscriptions.append(node.create_subscription(
            DianaRobotState, "/diana_robot_state_broadcaster/robot_state", robot_sample, qos_profile_sensor_data
        ))
        subscriptions.append(node.create_subscription(
            JointState, TARGET_TOPIC, target_sample, qos_profile_sensor_data
        ))
        deadline = time.monotonic() + (15 if action in ("verify", "follow") else 3)
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            if (action in ("verify", "follow") and samples["state"] == "IDLE"
                    and samples["sdk_first"] is not None
                    and samples["sdk_last"] - samples["sdk_first"] >= 1
                    and samples["target_received"] is not None
                    and time.monotonic() - samples["target_received"] < 0.5):
                break
        controllers = call("/controller_manager/list_controllers", ListControllers).controller
        components = call("/controller_manager/list_hardware_components", ListHardwareComponents).component
        interfaces = call("/controller_manager/list_hardware_interfaces", ListHardwareInterfaces).command_interfaces
        sdk_advance = (samples["sdk_last"] - samples["sdk_first"]) if samples["sdk_first"] is not None else 0
        print(json.dumps({
            "coordinator": samples["state"],
            "controllers": {controller.name: controller.state for controller in controllers},
            "hardware": {component.name: component.state.label for component in components},
            "sdk_time_advance_seconds": sdk_advance,
            "effort": [{"name": item.name, "available": item.is_available, "claimed": item.is_claimed}
                       for item in interfaces if item.name.endswith("/effort")],
            "target_publishers": [info.node_name for info in node.get_publishers_info_by_topic(TARGET_TOPIC)],
        }, indent=2), flush=True)
        if action in ("guard", "verify", "follow"):
            verify_released(controllers, interfaces)
            if samples["state"] != "IDLE":
                raise RuntimeError("Expected IDLE; startup will not change an operating robot")
            if not any(component.name == "DianaHardwareInterface" and component.state.label == "active"
                       for component in components) or sdk_advance < 0.5:
                raise RuntimeError("Hardware is not active or SDK feedback is frozen; use task stop, then task start")
            effort = [item for item in interfaces if item.name.endswith("/effort")]
            if not all(item.is_available for item in effort):
                raise RuntimeError("Effort interfaces are unavailable")
            publishers = node.get_publishers_info_by_topic(TARGET_TOPIC)
            if any(info.node_name != RELAY_NODE for info in publishers):
                raise RuntimeError("Manual target relay still exists; use task stop before task start")
            if action in ("verify", "follow") and (len(publishers) != 1 or samples["target_received"] is None
                                       or time.monotonic() - samples["target_received"] > 0.5):
                raise RuntimeError("Managed relay is not publishing fresh targets; inspect task logs")
            print("PASS: connected, fresh feedback, IDLE; movement controllers inactive", flush=True)

        if action == "follow":
            robot_type = os.environ.get("ROBOT_TYPE", "diana3")

            def check_streams():
                now = time.monotonic()
                if any(samples[key] is None or now - samples[key] > 0.5
                       for key in ("sdk_advanced", "target_received", "state_received")):
                    raise RuntimeError("SDK feedback, GELLO target, or coordinator state is stale")
                target = samples["target"]
                stamp = target.header.stamp.sec + target.header.stamp.nanosec / 1e9
                if not -0.05 <= node.get_clock().now().nanoseconds / 1e9 - stamp <= 0.5:
                    raise RuntimeError("GELLO target timestamp is stale or in the future")
                robot = samples["robot"]
                if any(getattr(robot.current_errors, field)
                       for field in robot.current_errors.get_fields_and_field_types()):
                    raise RuntimeError("Robot reports an active error")
                return alignment_degrees(target, robot.measured_joint_state, robot_type)

            def check_alignment():
                differences = check_streams()
                print("Initial joint differences (degrees): " + ", ".join(
                    f"J{i}={value:+.2f}" for i, value in enumerate(differences, 1)
                ), flush=True)
                if any(abs(value) > 90 for value in differences):
                    raise RuntimeError("Initial joint difference exceeds 90 degrees; align GELLO before following")

            def transition(service, expected, allowed):
                response = call("/controller_coordinator/" + service, Trigger)
                if not response.success:
                    raise RuntimeError(f"{service} rejected: {response.message}")
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=0.05)
                    check_streams()
                    if samples["state"] == expected:
                        print(f"PASS: {expected}", flush=True)
                        return
                    if samples["state"] not in allowed:
                        raise RuntimeError(f"Unexpected coordinator state: {samples['state']}")
                raise RuntimeError(f"Timed out waiting for {expected}")

            # No recovery or automatic retry: one explicit invocation, one start attempt.
            check_alignment()
            def terminate_follow(_signum, _frame):
                raise KeyboardInterrupt

            signal.signal(signal.SIGTERM, terminate_follow)
            try:
                transition("get_ready", "READY", ("IDLE",))
                check_alignment()
                transition("start_operating", "FOLLOWING", ("READY", "SYNCING"))
                deadline = time.monotonic() + 1
                while time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=0.05)
                    check_streams()
                    if samples["state"] != "FOLLOWING":
                        raise RuntimeError(f"Following interrupted: {samples['state']}")
                states = {item.name: item.state for item in
                          call("/controller_manager/list_controllers", ListControllers).controller}
                check_streams()
                if (states.get("joint_follower_controller") != "active"
                        or states.get("gravity_compensation_controller") != "inactive"
                        or samples["state"] != "FOLLOWING"):
                    raise RuntimeError("Following controller activation was not verified")
                print("Following started. This terminal is available; use task stop to stop.", flush=True)
            except BaseException:
                try:
                    stop()
                except Exception as error:
                    print(f"STOP could not be verified: {error}; use the hardware stop if needed",
                          file=sys.stderr, flush=True)
                raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("images", "guard", "verify", "status", "stop", "relay", "follow"))
    args = parser.parse_args()
    try:
        if args.action == "images":
            check_images()
        else:
            ros_action(args.action)
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

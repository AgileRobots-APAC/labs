#!/usr/bin/env python3
"""Resolve robot/ROS build profiles without building or starting services."""

from __future__ import annotations

import argparse
import json
import os
import shlex
from pathlib import Path


VERSION_PROFILES = {
    "humble": {
        "ROS_DISTRO": "humble",
        "ROS_PYTHON_VERSION": "3.10",
    },
    "jazzy": {
        "ROS_DISTRO": "jazzy",
        "ROS_PYTHON_VERSION": "3.12",
    },
}

# Candidate build configurations, not proof of runtime compatibility.
ROBOT_VERSION_MAP = {
    ("diana3", "humble"): "diana",
    ("diana3", "jazzy"): "diana",
    ("diana7", "humble"): "diana",
    ("diana7", "jazzy"): "diana",
    ("diana7g2", "humble"): "diana",
    ("diana7g2", "jazzy"): "diana",
    ("fr3", "jazzy"): "franka",
}


def read_env_file(path: Path | None) -> dict[str, str]:
    """Read the required variables without executing shell code."""
    values = {}
    if path is None:
        return values

    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith("export "):
            line = line[7:].strip()

        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or key not in {"ROBOT_TYPE", "ROS2_VERSION"}:
            continue

        tokens = shlex.split(value, comments=True, posix=True)
        if len(tokens) > 1:
            raise ValueError(f"{key} requires a single value")

        values[key] = tokens[0] if tokens else ""

    return values


def resolve_profile(robot_type: str, ros_version: str) -> dict[str, str]:
    """Resolve an explicitly listed robot/version combination."""
    robot_type = robot_type.strip().lower()
    ros_version = ros_version.strip().lower()

    if robot_type == "franka_fr3":
        robot_type = "fr3"

    if not robot_type or not ros_version:
        raise ValueError(
            "ROBOT_TYPE and ROS2_VERSION must both be provided"
        )

    key = (robot_type, ros_version)
    family = ROBOT_VERSION_MAP.get(key)

    if family is None:
        choices = ", ".join(
            f"{robot}/{ros}" for robot, ros in ROBOT_VERSION_MAP
        )
        raise ValueError(
            f"Unconfigured robot/version combination: "
            f"{robot_type}/{ros_version}. "
            f"Configured combinations: {choices}"
        )

    return {
        "ROBOT_FAMILY": family,
        "ROBOT_TYPE": robot_type,
        "ROS2_VERSION": ros_version,
        **VERSION_PROFILES[ros_version],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-file",
        type=Path,
        help="Deployment .env file",
    )
    parser.add_argument(
        "--robot-type",
        help="Override ROBOT_TYPE",
    )
    parser.add_argument(
        "--ros-version",
        help="Override ROS2_VERSION",
    )
    args = parser.parse_args()

    try:
        values = read_env_file(args.env_file)

        robot_type = (
            args.robot_type
            if args.robot_type is not None
            else os.environ.get(
                "ROBOT_TYPE", values.get("ROBOT_TYPE", "")
            )
        )
        ros_version = (
            args.ros_version
            if args.ros_version is not None
            else os.environ.get(
                "ROS2_VERSION", values.get("ROS2_VERSION", "")
            )
        )

        profile = resolve_profile(robot_type, ros_version)

    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(json.dumps(profile, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
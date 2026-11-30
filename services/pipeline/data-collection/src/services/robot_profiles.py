"""Robot profiles shared by collection services and build configuration tools.

Profiles describe robot identity, allowed ROS build configurations and
collection-side coordinator interfaces. They do not implement hardware control.
"""

from __future__ import annotations

#add
import argparse
import json
import os
import shlex
from pathlib import Path
#add

from typing import ClassVar


#add
# Allowed build configurations are not proof of runtime compatibility.
ROS_VERSION_PROFILES: dict[str, dict[str, str]] = {
    "humble": {
        "ROS_DISTRO": "humble",
        "ROS_PYTHON_VERSION": "3.10",
    },
    "jazzy": {
        "ROS_DISTRO": "jazzy",
        "ROS_PYTHON_VERSION": "3.12",
    },
}
#add


class RobotProfile:
    """Base profile; subclasses register automatically under their name and aliases."""

    NAME: ClassVar[str] = ""
    FAMILY: ClassVar[str] = ""
    ALIASES: ClassVar[tuple[str, ...]] = ()
    COORDINATOR_NODE: ClassVar[str] = "controller_coordinator"

    #add
    SUPPORTED_ROS: ClassVar[tuple[str, ...]] = ()
    #add

    _registry: ClassVar[dict[str, type[RobotProfile]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Register concrete profiles without replacing an existing model or alias."""
        super().__init_subclass__(**kwargs)
        if not cls.__dict__.get("NAME"):
            return
        if not cls.NAME.strip() or not cls.FAMILY.strip() or not cls.COORDINATOR_NODE.strip("/"):
            raise ValueError("Robot profiles require a name, family and coordinator node")
        names = {name.strip().lower() for name in (cls.NAME, *cls.ALIASES)}
        if "" in names:
            raise ValueError("Robot profile aliases must not be empty")
        conflicts = names.intersection(RobotProfile._registry)
        if conflicts:
            raise ValueError(f"Robot profile name(s) already registered: {sorted(conflicts)}")
        RobotProfile._registry.update(dict.fromkeys(names, cls))

    @property
    def name(self) -> str:
        """Return the canonical model name."""
        return self.NAME

    @property
    def family(self) -> str:
        """Return the robot family, independently of its model."""
        return self.FAMILY

    def coordinator_path(self, namespace: str, endpoint: str) -> str:
        """Resolve a coordinator service or topic under the robot's namespace."""
        parts = (namespace.strip("/"), self.COORDINATOR_NODE.strip("/"), endpoint.strip("/"))
        return "/" + "/".join(part for part in parts if part)

    #add
    def build_profile(self, ros_version: str) -> dict[str, str]:
        """Resolve the explicitly allowed ROS build configuration."""
        ros_version = ros_version.strip().lower()

        if (
            ros_version not in self.SUPPORTED_ROS
            or ros_version not in ROS_VERSION_PROFILES
        ):
            supported = ", ".join(self.SUPPORTED_ROS) or "none"
            raise ValueError(
                f"Unconfigured robot/version combination: "
                f"{self.name}/{ros_version}. "
                f"Supported ROS versions for {self.name}: {supported}"
            )

        return {
            "ROBOT_FAMILY": self.family,
            "ROBOT_TYPE": self.name,
            "ROS2_VERSION": ros_version,
            **ROS_VERSION_PROFILES[ros_version],
        }
    #add

    @classmethod
    def supported_robots(cls) -> list[str]:
        """Return registered canonical model names, excluding aliases."""
        return sorted({profile.NAME for profile in cls._registry.values()})

    @classmethod
    def is_supported(cls, robot_name: str) -> bool:
        """Check whether a follower device names a registered robot model."""
        return robot_name.strip().lower() in cls._registry


class FR3Profile(RobotProfile):
    """Franka Research 3, including the existing station device name."""

    NAME = "fr3"
    FAMILY = "franka"
    ALIASES = ("franka_fr3",)
    SUPPORTED_ROS = ("jazzy",)


class DianaProfile(RobotProfile):
    """Shared collection-side coordinator contract for Diana models."""

    FAMILY = "diana"
    SUPPORTED_ROS = ("humble", "jazzy")


class Diana3Profile(DianaProfile):
    """Diana3 collection profile."""

    NAME = "diana3"


class Diana7Profile(DianaProfile):
    """Diana7 collection profile; requires a compatible external coordinator."""

    NAME = "diana7"


class Diana7G2Profile(DianaProfile):
    """Diana7G2 collection profile; requires a compatible external coordinator."""

    NAME = "diana7g2"


def create_robot_profile(robot_name: str) -> RobotProfile:
    """Create a registered model profile by name or alias, case-insensitively."""
    profile_type = RobotProfile._registry.get(robot_name.strip().lower())
    if profile_type is None:
        raise ValueError(f"Unsupported robot {robot_name!r}. Supported: {RobotProfile.supported_robots()}")
    return profile_type()


#add
def resolve_profile(robot_type: str, ros_version: str) -> dict[str, str]:
    """Resolve build settings through the shared robot registry."""
    robot_type = robot_type.strip().lower()
    ros_version = ros_version.strip().lower()

    if not robot_type or not ros_version:
        raise ValueError(
            "ROBOT_TYPE and ROS2_VERSION must both be provided"
        )

    profile = create_robot_profile(robot_type)
    return profile.build_profile(ros_version)


def read_env_file(path: Path | None) -> dict[str, str]:
    """Read the required variables without executing shell code."""
    values: dict[str, str] = {}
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolve robot/ROS build profiles."
    )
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
#add

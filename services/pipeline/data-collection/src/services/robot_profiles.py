"""Robot model registry for the data-collection controller-coordinator interface.

Profiles describe the collection-side ROS contract, not robot kinematics or
hardware control. A matching controller coordinator must run separately.
"""

from __future__ import annotations

from typing import ClassVar


class RobotProfile:
    """Base profile; subclasses register automatically under their name and aliases."""

    NAME: ClassVar[str] = ""
    FAMILY: ClassVar[str] = ""
    ALIASES: ClassVar[tuple[str, ...]] = ()
    COORDINATOR_NODE: ClassVar[str] = "controller_coordinator"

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


class DianaProfile(RobotProfile):
    """Shared collection-side coordinator contract for Diana models."""

    FAMILY = "diana"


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

import pytest

from services.robot_profiles import RobotProfile, create_robot_profile


@pytest.mark.parametrize(
    ("device", "model", "family"),
    [
        ("franka_fr3", "fr3", "franka"),
        ("fr3", "fr3", "franka"),
        (" FRANKA_FR3 ", "fr3", "franka"),
        ("diana3", "diana3", "diana"),
        ("DIANA7", "diana7", "diana"),
        ("diana7g2", "diana7g2", "diana"),
    ],
)
def test_model_names_and_legacy_aliases(device: str, model: str, family: str) -> None:
    assert RobotProfile.is_supported(device)
    profile = create_robot_profile(device)
    assert profile.name == model
    assert profile.family == family


@pytest.mark.parametrize("device", ["", "unknown_arm", "robotiq_2f_85"])
def test_unknown_devices_are_not_registered_as_arms(device: str) -> None:
    assert not RobotProfile.is_supported(device)
    with pytest.raises(ValueError, match=r"Unsupported robot.*Supported:"):
        create_robot_profile(device)


def test_new_model_can_register_its_own_coordinator_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RobotProfile, "_registry", dict(RobotProfile._registry))

    class CustomProfile(RobotProfile):
        NAME = "custom_arm"
        FAMILY = "custom"
        ALIASES = ("legacy_custom",)
        COORDINATOR_NODE = "custom_coordinator"

    profile = create_robot_profile("LEGACY_CUSTOM")
    assert isinstance(profile, CustomProfile)
    assert profile.coordinator_path("/left/", "state") == "/left/custom_coordinator/state"
    assert profile.coordinator_path("", "get_ready") == "/custom_coordinator/get_ready"
    assert "custom_arm" in RobotProfile.supported_robots()
    assert "legacy_custom" not in RobotProfile.supported_robots()


def test_duplicate_registration_does_not_replace_existing_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RobotProfile, "_registry", dict(RobotProfile._registry))
    original_type = type(create_robot_profile("franka_fr3"))

    with pytest.raises(ValueError, match="already registered"):

        class ConflictingProfile(RobotProfile):
            NAME = "conflicting_arm"
            FAMILY = "custom"
            ALIASES = ("FRANKA_FR3",)

    assert type(create_robot_profile("franka_fr3")) is original_type
    assert not RobotProfile.is_supported("conflicting_arm")

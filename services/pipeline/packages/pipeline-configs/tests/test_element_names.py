import pytest

from pipeline_configs import ElementNameMismatchError, resolve_element_indices


def test_resolves_each_element_to_its_published_index() -> None:
    assert resolve_element_indices(["joint1", "joint2", "joint3"], ["joint3", "joint1", "joint2"]) == [1, 2, 0]


def test_matches_after_an_underscore_delimited_prefix() -> None:
    assert resolve_element_indices(["joint1", "joint2"], ["left_joint2", "left_joint1"]) == [1, 0]


def test_a_longer_name_is_not_a_match() -> None:
    with pytest.raises(ElementNameMismatchError) as exc_info:
        resolve_element_indices(["joint1"], ["joint10"])

    assert exc_info.value.missing == ("joint1",)


def test_a_name_merely_containing_the_element_is_not_a_match() -> None:
    with pytest.raises(ElementNameMismatchError) as exc_info:
        resolve_element_indices(["joint1"], ["robot/joint1_link"])

    assert exc_info.value.missing == ("joint1",)


def test_reports_every_missing_element() -> None:
    with pytest.raises(ElementNameMismatchError) as exc_info:
        resolve_element_indices(["joint1", "gripper", "joint9"], ["joint1", "joint2"])

    assert exc_info.value.missing == ("gripper", "joint9")
    assert exc_info.value.ambiguous == ()


def test_reports_an_element_matching_more_than_one_published_name() -> None:
    with pytest.raises(ElementNameMismatchError) as exc_info:
        resolve_element_indices(["joint1", "joint2"], ["left_joint1", "right_joint1", "joint2"])

    assert exc_info.value.missing == ()
    assert exc_info.value.ambiguous == ("joint1",)


def test_mismatch_is_a_value_error_naming_the_elements() -> None:
    with pytest.raises(ValueError, match="gripper"):
        resolve_element_indices(["gripper"], ["joint1"])

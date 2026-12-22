import argparse

import pytest

from cli_types import positive_int


@pytest.mark.parametrize("value", ["0", "-1", "7.5", "nan", "thirty"])
def test_a_value_that_is_not_a_positive_whole_number_is_rejected(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="positive whole number"):
        positive_int(value)


def test_a_positive_whole_number_is_parsed() -> None:
    assert positive_int("30") == 30

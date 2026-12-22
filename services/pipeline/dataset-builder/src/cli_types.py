"""Argparse value types shared by the CLI entry points."""

import argparse


def positive_int(value: str) -> int:
    """Parse a strictly positive integer."""
    error = argparse.ArgumentTypeError(f"Invalid value '{value}' (expected a positive whole number)")
    try:
        number = int(value)
    except ValueError as exc:
        raise error from exc
    if number <= 0:
        raise error
    return number

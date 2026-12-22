from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import PackageNotFoundError


def trainer_version_failure(pinned: str, installed: Callable[[str], str]) -> str | None:
    """`trainer_version: <why>` when the image does not install the pinned trainer, else None."""
    package, separator, expected = pinned.partition("==")
    if not separator:
        return f"trainer_version: {pinned!r} is not <package>==<version>"
    try:
        actual = installed(package)
    except PackageNotFoundError:
        return f"trainer_version: job pins {pinned}, image does not install {package}"
    if actual != expected:
        return f"trainer_version: job pins {pinned}, image installs {actual}"
    return None

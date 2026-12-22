from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


class CommandRunner(Protocol):
    def run(self, argv: list[str]) -> CommandResult: ...


class SubprocessCommandRunner:
    def __init__(self, timeout_seconds: float = 10) -> None:
        self._timeout_seconds = timeout_seconds

    def run(self, argv: list[str]) -> CommandResult:
        try:
            completed = subprocess.run(  # noqa: S603 - argv list without a shell
                argv,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return CommandResult(returncode=127, stdout="", stderr=str(error))
        return CommandResult(returncode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)

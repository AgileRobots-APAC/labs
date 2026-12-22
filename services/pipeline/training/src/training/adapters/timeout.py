from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from typing import TypeVar

Result = TypeVar("Result")


class ThreadTimeoutRunner:
    def __init__(self, timeout_seconds: float) -> None:
        self._timeout_seconds = timeout_seconds

    def call(self, function: Callable[..., Result], *args: object) -> Result:
        results: queue.Queue[Result | BaseException] = queue.Queue(maxsize=1)

        def invoke() -> None:
            try:
                results.put(function(*args))
            except BaseException as error:
                results.put(error)

        threading.Thread(target=invoke, daemon=True).start()
        try:
            result = results.get(timeout=self._timeout_seconds)
        except queue.Empty:
            raise TimeoutError(f"{function.__qualname__} exceeded {self._timeout_seconds}s") from None
        if isinstance(result, BaseException):
            raise result
        return result

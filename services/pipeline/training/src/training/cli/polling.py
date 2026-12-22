from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Protocol, cast

from training.cli.ports import JsonObject, JsonValue

TERMINAL_STATES = frozenset({"SUCCEEDED", "FAILED", "CANCELLED", "PUBLISH_FAILED", "UNKNOWN"})


class PollingClient(Protocol):
    def get_job(self, job_id: str) -> JsonObject: ...

    def logs(self, job_id: str, cursor: str | None = None) -> JsonValue: ...


def watch_job(
    client: PollingClient,
    job_id: str,
    interval: float,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[JsonObject]:
    while True:
        record = client.get_job(job_id)
        yield record
        if record.get("state") in TERMINAL_STATES:
            return
        sleep(interval)


def follow_logs(
    client: PollingClient,
    job_id: str,
    cursor: str | None,
    interval: float,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[str]:
    while True:
        page = cast(JsonObject, client.logs(job_id, cursor))
        yield from cast(list[str], page["lines"])
        next_cursor = cast(str | None, page.get("next_cursor"))
        terminal = client.get_job(job_id).get("state") in TERMINAL_STATES
        # A drained backend hands back the cursor it was given, so only a new one can have more lines
        if next_cursor is not None and next_cursor != cursor:
            cursor = next_cursor
            continue
        if terminal:
            return
        sleep(interval)

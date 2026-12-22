from __future__ import annotations

from collections.abc import Iterable

from pydantic import ValidationError

from training.domain.models import Progress, ProgressEvent


def progress_events(lines: Iterable[str]) -> list[ProgressEvent]:
    # A malformed line is skipped, never fatal: a dropped point is harmless, a failed read is not
    events = []
    for line in lines:
        try:
            events.append(ProgressEvent.model_validate_json(line))
        except ValidationError:
            continue
    return events


def latest_progress(events: Iterable[ProgressEvent]) -> Progress | None:
    latest: ProgressEvent | None = None
    eval_loss: float | None = None
    for event in events:
        if event.event == "step":
            latest = event
        elif event.event == "eval":
            eval_loss = event.loss
    if latest is None:
        return None
    details = [
        f"loss={latest.loss}" if latest.loss is not None else None,
        f"lr={latest.lr}" if latest.lr is not None else None,
        f"eval_loss={eval_loss}" if eval_loss is not None else None,
    ]
    message = " ".join(detail for detail in details if detail) or None
    return Progress(current=latest.step, total=latest.total, message=message, loss=latest.loss, eval_loss=eval_loss)

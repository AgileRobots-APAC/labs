from __future__ import annotations

import re
from contextlib import suppress
from dataclasses import dataclass

# lerobot renders the metrics line's step through format_big_number (utils.py), so from step 1000 on
# it reads `step:1K`/`step:50K` and only the leading digits survive. Capturing the suffix is what
# keeps those lines from being dropped; _SCALE turns them back into a magnitude.
_STEP = re.compile(r"\bstep\s*[:=]?\s*(\d+)([KMBTQ]?)\b", re.IGNORECASE)
# "Checkpoint policy after step 50000" — a raw int, and the only exact step lerobot prints past 999
_CHECKPOINT = re.compile(r"\bcheckpoint\b.*\bafter step\b", re.IGNORECASE)
_SCALE = {"": 1, "K": 10**3, "M": 10**6, "B": 10**9, "T": 10**12, "Q": 10**15}
# `step 10000: eval_loss=0.1234` (lerobot_train.py), a raw int like the checkpoint line; `\bloss` cannot match inside it
_EVAL = re.compile(r"\bstep\s+(\d+):\s*eval_loss\s*[:=]\s*([0-9.eE+-]+)")
# AverageMeter renders each metric as `<name>:<avg>`; the display names are set in lerobot_train.py
_METRICS = (
    ("loss", re.compile(r"\bloss\s*[:=]\s*([0-9.eE+-]+)")),
    ("grad_norm", re.compile(r"\bgrdn\s*[:=]\s*([0-9.eE+-]+)")),
    ("lr", re.compile(r"\blr\s*[:=]\s*([0-9.eE+-]+)")),
    ("epoch", re.compile(r"\bepch\s*[:=]\s*([0-9.eE+-]+)")),
)


def build_trainer_command(argv: list[str], gpu_count: int) -> list[str]:
    if gpu_count == 1:
        return argv
    return [
        "accelerate",
        "launch",
        "--multi_gpu",
        f"--num_processes={gpu_count}",
        "--num_machines=1",
        "--no_python",
        *argv,
    ]


@dataclass(frozen=True)
class TrainerLine:
    step: int
    # A suffixed step has been rounded to three significant digits and cannot be trusted; an
    # unsuffixed one is either below 1000 or came from a line that prints the raw int.
    rounded: bool
    checkpoint: bool
    metrics: dict[str, float]


def parse_trainer_line(line: str) -> TrainerLine | None:
    match = _STEP.search(line)
    if match is None:
        return None
    suffix = match.group(2).upper()
    metrics: dict[str, float] = {}
    for key, pattern in _METRICS:
        found = pattern.search(line)
        if found is not None:
            with suppress(ValueError):
                metrics[key] = float(found.group(1))
    return TrainerLine(
        step=int(match.group(1)) * _SCALE[suffix],
        rounded=bool(suffix),
        checkpoint=_CHECKPOINT.search(line) is not None,
        metrics=metrics,
    )


class TrainerProgress:
    """Turns trainer stdout into progress events carrying exact step numbers.

    lerobot logs the metrics line every `log_freq` steps but prints the step rounded, so the count
    between two exact steps is what recovers it. Checkpoint lines print the raw step and re-anchor
    the count, which also absorbs a resume: the first checkpoint after one corrects any offset
    inherited from the rounded step the count started on.
    """

    def __init__(self, log_freq: int, total_steps: int | None = None) -> None:
        self._log_freq = log_freq
        self._total = {"total": total_steps} if total_steps is not None else {}
        self._step: int | None = None

    def observe(self, line: str) -> dict[str, object] | None:
        evaluation = _EVAL.search(line)
        if evaluation is not None:
            return self._eval_event(int(evaluation.group(1)), evaluation.group(2))
        parsed = parse_trainer_line(line)
        if parsed is None:
            return None
        if parsed.checkpoint:
            self._step = parsed.step
            return {"event": "checkpoint", "step": parsed.step}
        if not parsed.rounded or self._log_freq <= 0 or self._step is None:
            step = parsed.step
        else:
            step = self._step + self._log_freq
        self._step = step
        return {"event": "step", "step": step, **self._total, **parsed.metrics}

    def _eval_event(self, step: int, loss: str) -> dict[str, object] | None:
        try:
            value = float(loss)
        except ValueError:
            return None
        self._step = step
        return {"event": "eval", "step": step, "loss": value}

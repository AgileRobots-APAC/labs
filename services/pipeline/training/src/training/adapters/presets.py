from __future__ import annotations

import json
import re
from pathlib import Path

from training.application.catalog import RECOMMENDED_INSTANCE, Preset
from training.domain.models import CompactSubmitJob

# A preset is named `<recipe>-<where>-<gpus>gpu-<memory>gb`: `<where>` selects its backend, and `<memory>` is the
# per-GPU memory its batch size was sized for (README "Presets")
_BACKEND_BY_WHERE = {"local": "local", "aws": "aws_batch"}
_NAME = re.compile(r".+-(?P<where>[a-z]+)-(?P<gpus>\d+)gpu-(?P<memory>\d+)gb")
_PATTERN = f"<recipe>-<{'|'.join(_BACKEND_BY_WHERE)}>-<gpus>gpu-<memory>gb.json"


def load_presets(directory: Path) -> tuple[Preset, ...]:
    return tuple(read_preset(path) for path in sorted(directory.glob("*.json")))


def read_preset(path: Path) -> Preset:
    content = json.loads(path.read_text())
    instance = content.pop(RECOMMENDED_INSTANCE, None)
    request = CompactSubmitJob.model_validate(content)
    name = _NAME.fullmatch(path.stem)
    backend = _BACKEND_BY_WHERE.get(name["where"]) if name else None
    if name is None or backend is None:
        raise ValueError(f"preset {path.name} must be named {_PATTERN}")
    if int(name["gpus"]) != request.resources.gpu_count:
        raise ValueError(f"preset {path.name} names {name['gpus']} GPUs but requests {request.resources.gpu_count}")
    # A local job runs on whatever GPU the station has, so only a Batch queue can be steered to an instance
    if backend == "aws_batch" and not isinstance(instance, str):
        raise ValueError(f"preset {path.name} must set {RECOMMENDED_INSTANCE} to the instance type it is sized for")
    if backend != "aws_batch" and instance is not None:
        raise ValueError(f"preset {path.name} runs locally, so it cannot set {RECOMMENDED_INSTANCE}")
    return Preset(
        name=path.stem,
        backend=backend,
        gpu_memory_gb=int(name["memory"]),
        recommended_instance=instance,
        request=request,
    )

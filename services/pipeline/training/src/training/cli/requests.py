from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import cast

from training.application.catalog import RECOMMENDED_INSTANCE
from training.cli.ports import JsonObject

# Env expansion would be a fourth parameter layer beside the file, the flags and the recipe defaults
_INTERPOLATION = re.compile(r"\$\{?[A-Za-z_]")
OVERRIDE_FLAGS = {
    "dataset": "--dataset",
    "output": "--output",
    "base_checkpoint": "--base-checkpoint",
    "image_digest": "--image",
}
RESOURCE_FLAGS = {"gpu_count": "--gpus", "vcpu": "--vcpu", "memory_mib": "--memory-mib"}


def compact_request(
    content: str,
    overrides: Mapping[str, str | None],
    *,
    smoke: bool,
    resources: Mapping[str, int | None] | None = None,
) -> JsonObject:
    """The request file, without its preset-only key, with explicit flags applied over its fields."""
    request = cast(JsonObject, json.loads(content))
    request.pop(RECOMMENDED_INSTANCE, None)
    request |= {field: value for field, value in overrides.items() if value is not None}
    resource_overrides = {field: value for field, value in (resources or {}).items() if value is not None}
    if resource_overrides:
        request["resources"] = cast(JsonObject, request.get("resources") or {}) | resource_overrides
    if smoke:
        request["smoke"] = True
    _reject_interpolation(request, prefix="")
    return request


def _reject_interpolation(value: object, prefix: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_interpolation(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, str) and _INTERPOLATION.search(value):
        hint = f"pass {OVERRIDE_FLAGS[prefix]}" if prefix in OVERRIDE_FLAGS else "write the value into the file"
        raise ValueError(f"{prefix}: environment interpolation is not supported; {hint}")

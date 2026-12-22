"""What a family loader hands the session: the policy and its overrides for the checkpoint's saved preprocessor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LoadedPolicy:
    """A constructed policy and the family's overrides for its saved preprocessor steps."""

    policy: Any
    preprocessor_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    def processor_overrides(self, device: str) -> dict[str, dict[str, Any]]:
        """The family's overrides plus the sidecar's device, which no family may change."""
        return {**self.preprocessor_overrides, "device_processor": {"device": device}}

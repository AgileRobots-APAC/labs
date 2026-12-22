"""Neutral observation/action types shared across the inference pipeline.

These are the pipeline's own vocabulary: model-specific shaping happens in the
per-loader adapters, never here. Kept intentionally small — the prototype only
needs enough structure to move a chunk from the policy client to the ROS 2
publisher.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from numpy.typing import NDArray


@dataclass
class Observation:
    """A single, model-agnostic observation snapshot.

    Attributes:
        state: Named proprioceptive arrays (e.g. ``left_arm`` (7,), ``left_gripper`` (1,)).
        images: Named camera frames as ``HxWx3`` ``uint8`` arrays keyed by model-side name.
        instruction: The live language instruction for VLA policies.
    """

    state: dict[str, NDArray[Any]] = field(default_factory=dict)
    images: dict[str, NDArray[Any]] = field(default_factory=dict)
    instruction: str = ""


@dataclass
class ActionChunk:
    """A policy output: one ``(T, D)`` array per action key.

    A policy that replans every tick returns ``T = 1``; chunk-producing policies return ``T > 1``
    for the buffer to drain.
    """

    actions: dict[str, NDArray[Any]]

    def horizon(self) -> int:
        """Return the temporal horizon ``T`` (rows) of the chunk."""
        if not self.actions:
            return 0
        return int(next(iter(self.actions.values())).shape[0])

    def first_action(self) -> Action:
        """Return the first action without consuming or modifying the chunk."""
        if self.horizon() == 0:
            raise ValueError("Cannot extract an action from an empty chunk")
        return Action(values={key: values[0].copy() for key, values in self.actions.items()})

    def __post_init__(self) -> None:
        """Reject action keys that disagree on the horizon T."""
        horizons = {k: v.shape[0] for k, v in self.actions.items()}
        if len(set(horizons.values())) > 1:
            raise ValueError(f"ActionChunk keys disagree on horizon T: {horizons}")


@dataclass
class Action:
    """A single control-tick action: one ``(D,)`` array per action key."""

    values: dict[str, NDArray[Any]]


@dataclass(frozen=True)
class ObservationSpec:
    """What a checkpoint expects on its input side (optional, for pre-flight checks).

    Unused until a policy derives its spec from the checkpoint; defined so the Policy
    Protocol stays stable once space pre-flight is enabled.
    """

    cameras: tuple[str, ...] = ()
    state_dim: int = 0
    requires_instruction: bool = False


@dataclass(frozen=True)
class ActionSpec:
    """What a checkpoint emits on its action side (optional, for pre-flight checks)."""

    keys: tuple[str, ...] = ()
    dim: int = 0

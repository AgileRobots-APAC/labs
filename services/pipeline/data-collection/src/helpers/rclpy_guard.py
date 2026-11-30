"""Safe rclpy initialization helper.

Provides a process-wide guard to ensure rclpy.init() is only called once.
This avoids RuntimeError: Context.init() must only be called once when multiple
components attempt to initialize the ROS client library.

API:
- safe_init(args: list[str] | None = None) -> None
- is_initialized() -> bool

Note: We intentionally do not call rclpy.shutdown() globally here because
other parts of the process may still use ROS. Callers that create/destroy
nodes should destroy nodes, but not shutdown rclpy unless they own the
global lifecycle.
"""

from __future__ import annotations

import threading

import rclpy
from rclpy.signals import SignalHandlerOptions

_guard_lock = threading.Lock()
_initialized = False

_shutdown_started = threading.Event()


def is_shutting_down() -> bool:
    """Return whether application shutdown has started."""
    return _shutdown_started.is_set()


def begin_shutdown() -> None:
    """Prevent ROS initialization once application shutdown starts."""
    with _guard_lock:
        _shutdown_started.set()


def is_initialized() -> bool:
    """Return the actual ROS context state."""
    return bool(rclpy.ok())


def safe_init(args: list[str] | None = None) -> None:
    """Initialize the ROS context without installing signal handlers."""
    global _initialized  # noqa: PLW0603

    with _guard_lock:
        if _shutdown_started.is_set():
            raise RuntimeError("Application is shutting down; ROS initialization is forbidden")

        if rclpy.ok():
            return

        if _initialized:
            raise RuntimeError(
                "ROS context became invalid; automatic context reinitialization is forbidden"
            )

        rclpy.init(
            args=args,
            signal_handler_options=SignalHandlerOptions.NO,
        )
        _initialized = True


def safe_shutdown() -> None:
    """Shut down the context initialized by this helper."""
    global _initialized  # noqa: PLW0603

    begin_shutdown()

    with _guard_lock:
        try:
            if _initialized and rclpy.ok():
                rclpy.shutdown()
        finally:
            _initialized = False
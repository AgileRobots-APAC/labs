"""gRPC ``PolicyService`` for the LeRobot sidecar.

Exposes Load/Reset/Predict/Unload, backed by per-session ``LeRobotPolicyWrapper``s. Weights load
in-process on Load (this sidecar *is* the model server), so Unload of the
last-referencing session frees the GPU by dropping the wrapper and emptying the CUDA cache.
"""

from __future__ import annotations

import os
import signal
import threading
import uuid
from concurrent import futures

import grpc
from loguru import logger
from pipeline_configs.policy_contract import (
    load_policy_contract,
    policy_contract_filename,
)
from pipeline_wire import to_named_array

import heap
import inference_pb2
import inference_pb2_grpc
from configs.lerobot import (
    LeRobotConfig,
    load_lerobot_config,
)
from policy_wrapper import (
    LeRobotPolicyWrapper,
    decode_request_images,
    decode_request_state,
)

_MAX_MESSAGE_BYTES = 64 * 1024 * 1024
# Policy families this sidecar serves; each needs its contract mounted
_SERVED_POLICY_TYPES = ("gr00t", "pi05", "molmoact2")


class PolicyServicer(inference_pb2_grpc.PolicyServiceServicer):
    """Load/Reset/Predict/Unload backed by per-session LeRobot policy wrappers."""

    def __init__(self, config: LeRobotConfig) -> None:
        """Bind the servicer to its config."""
        self._config = config
        self._sessions: dict[str, LeRobotPolicyWrapper] = {}
        # Serializes _sessions mutations; Load/Unload run on the gRPC thread pool.
        self._sessions_lock = threading.Lock()

    def Load(self, request: inference_pb2.LoadRequest, context: grpc.ServicerContext) -> inference_pb2.LoadReply:  # noqa: N802
        """Construct the policy for ``(policy_type, checkpoint)`` and open a session."""
        try:
            # The engine stages into <checkpoints_mount_dir>/<policy_type>/; the sidecar mounts that
            # same root, so the staged ref resolves to the same files here.
            checkpoint_dir = os.path.join(
                self._config.checkpoints_mount_dir,
                request.policy_type,
                request.checkpoint,
            )
            if not os.path.exists(checkpoint_dir):
                raise FileNotFoundError(f"Checkpoint {request.checkpoint} not found at {checkpoint_dir}")
            wrapper = LeRobotPolicyWrapper(request.policy_type, checkpoint_dir, dict(request.kwargs))
        except Exception as e:
            logger.exception("Load failed")
            return inference_pb2.LoadReply(ok=False, message=str(e))
        # A handler outlives its caller's deadline; registering then would pin weights under an id nobody holds
        if not context.is_active():
            logger.warning(f"Load of {request.policy_type!r} finished after its caller gave up; freeing it")
            try:
                wrapper.close()
            except Exception:
                logger.exception("Policy close failed for an abandoned Load")
            return inference_pb2.LoadReply(ok=False, message="load abandoned by caller")
        session_id = uuid.uuid4().hex
        with self._sessions_lock:
            self._sessions[session_id] = wrapper
        heap.settle()
        logger.info(f"Loaded lerobot policy {request.policy_type!r} session {session_id}")
        return inference_pb2.LoadReply(ok=True, message="loaded", session_id=session_id)

    def Reset(self, request: inference_pb2.ResetRequest, context: grpc.ServicerContext) -> inference_pb2.ResetReply:  # noqa: N802
        """Clear the policy's temporal queue for a session."""
        with self._sessions_lock:
            wrapper = self._sessions.get(request.session_id)
        if wrapper is None:
            return inference_pb2.ResetReply(ok=False, message=f"unknown session {request.session_id}")
        try:
            wrapper.reset()
        except Exception as e:
            logger.exception("Reset failed")
            return inference_pb2.ResetReply(ok=False, message=str(e))
        return inference_pb2.ResetReply(ok=True, message="reset")

    def Unload(self, request: inference_pb2.UnloadRequest, context: grpc.ServicerContext) -> inference_pb2.UnloadReply:  # noqa: N802
        """Drop a session and free its VRAM.

        Idempotent for an unknown/already-gone session (returns ok=False) so an engine retrying
        after a sidecar restart never wedges.
        """
        with self._sessions_lock:
            closing = [self._sessions.pop(request.session_id)] if request.session_id in self._sessions else []
            sessions_left = len(self._sessions)
        if not closing:
            return inference_pb2.UnloadReply(ok=False, message=f"unknown session {request.session_id}")
        errors = _close_and_free(closing, "unload")
        if errors:
            return inference_pb2.UnloadReply(ok=False, message=errors[0])
        logger.info(f"Unloaded lerobot session {request.session_id}; {sessions_left} remaining")
        return inference_pb2.UnloadReply(ok=True, message="unloaded")

    def UnloadAll(  # noqa: N802
        self, request: inference_pb2.UnloadAllRequest, context: grpc.ServicerContext
    ) -> inference_pb2.UnloadAllReply:
        """Drop every session; called by the engine at startup to clear sessions orphaned by a crash/restart."""
        with self._sessions_lock:
            closing = list(self._sessions.values())
            self._sessions.clear()
        dropped = len(closing)
        errors = _close_and_free(closing, "UnloadAll")
        logger.info(f"UnloadAll dropped {dropped} lerobot session(s), {len(errors)} of them uncleanly")
        if errors:
            return inference_pb2.UnloadAllReply(ok=False, message="; ".join(errors), sessions_dropped=dropped)
        return inference_pb2.UnloadAllReply(ok=True, message="unloaded", sessions_dropped=dropped)

    def Predict(  # noqa: N802
        self, request: inference_pb2.PredictRequest, context: grpc.ServicerContext
    ) -> inference_pb2.PredictReply:
        """Run one prediction and return the action chunk."""
        wrapper = self._sessions.get(request.session_id)
        if wrapper is None:
            return inference_pb2.PredictReply(ok=False, message=f"unknown session {request.session_id}")
        try:
            state = decode_request_state(request.state)
            images = decode_request_images(request.images)
            action = wrapper.predict(state, images, request.instruction)
        except Exception as e:
            logger.exception("Predict failed")
            return inference_pb2.PredictReply(ok=False, message=str(e))
        reply = inference_pb2.PredictReply(ok=True, message="ok")
        # Per-station (T, D) slices; a wrong shape fails loud downstream via ActionChunk's horizon check.
        for key, arr in action.items():
            to_named_array(arr, reply.action[key])
        return reply


def _close_and_free(wrappers: list[LeRobotPolicyWrapper], operation: str) -> list[str]:
    """Close the sessions, emptying the list it takes over, free their weights; return close errors."""
    with heap.thawed():
        try:
            errors = [error for error in (_close(wrapper, operation) for wrapper in wrappers) if error is not None]
        finally:
            # A reference surviving the thawed block would freeze the closed weights again, unfreeable
            wrappers.clear()
    return errors


def _close(wrapper: LeRobotPolicyWrapper, operation: str) -> str | None:
    try:
        wrapper.close()  # in-process weights: free VRAM explicitly (no container to kill)
    except Exception as e:
        logger.exception(f"Policy close failed during {operation}")
        return str(e)
    return None


def serve() -> None:
    """Start the gRPC server and block until signalled."""
    config: LeRobotConfig = load_lerobot_config()
    # Fail at boot on a missing/invalid contract rather than at the first Load of that family
    for policy_type in _SERVED_POLICY_TYPES:
        load_policy_contract(policy_contract_filename(policy_type))
    logger.info(f"Policy contracts loaded for {', '.join(_SERVED_POLICY_TYPES)}")
    endpoint = config.grpc_endpoint
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=4),
        options=[
            ("grpc.max_send_message_length", _MAX_MESSAGE_BYTES),
            ("grpc.max_receive_message_length", _MAX_MESSAGE_BYTES),
        ],
    )
    inference_pb2_grpc.add_PolicyServiceServicer_to_server(PolicyServicer(config), server)
    server.add_insecure_port(endpoint)
    server.start()
    logger.info(f"lerobot PolicyService listening on {endpoint}")

    # Stop unblocks wait_for_termination so any teardown runs. Handles SIGTERM and SIGINT (deployment
    # compose sets stop_signal). Grace lets an in-flight Predict finish.
    def _handle_stop(signum: int, *_: object) -> None:
        logger.info(f"Signal {signum} received; stopping gRPC server")
        server.stop(grace=5)

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    server.wait_for_termination()


if __name__ == "__main__":
    serve()

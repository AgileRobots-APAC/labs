"""``LocalServerTransport`` — the single gRPC client seam to every model sidecar.

One long-lived HTTP/2 channel per sidecar (never per-call connect), so the
per-tick sidecar hop stays localhost-cheap. Generated stubs are imported
lazily so pure-Python units (adapters, buffer) import without the codegen output.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger
from pipeline_wire import encode_jpeg, from_named_array, to_named_array

from models.observation import ActionChunk, Observation

if TYPE_CHECKING:
    import inference_pb2

# gRPC channel options: allow large multi-camera predict payloads.
_MAX_MESSAGE_BYTES = 64 * 1024 * 1024
# Bounds the startup cleanup call so a sidecar that isn't up yet never delays engine readiness
_UNLOAD_ALL_TIMEOUT_S = 5.0
# Reset and Unload are bookkeeping on an existing session
_SESSION_TIMEOUT_S = 10.0


class LocalServerTransport:
    """Thin gRPC client wrapping the prototype ``PolicyService`` contract."""

    def __init__(self, endpoint: str, *, load_timeout_s: float, predict_timeout_s: float) -> None:
        """Store the endpoint; the channel is opened lazily on first use."""
        self._endpoint = endpoint
        self._load_timeout_s = load_timeout_s
        self._predict_timeout_s = predict_timeout_s
        self._channel: Any = None
        self._stub: Any = None
        self._pb: Any = None

    def _ensure_channel(self) -> None:
        if self._stub is not None:
            return
        import grpc  # noqa: PLC0415

        # Stubs are generated into src/ at build time (see inference.dockerfile),
        # so they import as top-level modules and inference_pb2_grpc can find
        # inference_pb2 as a sibling.
        import inference_pb2  # noqa: PLC0415
        import inference_pb2_grpc  # noqa: PLC0415

        self._pb = inference_pb2
        self._channel = grpc.insecure_channel(
            self._endpoint,
            options=[
                ("grpc.max_send_message_length", _MAX_MESSAGE_BYTES),
                ("grpc.max_receive_message_length", _MAX_MESSAGE_BYTES),
            ],
        )
        self._stub = inference_pb2_grpc.PolicyServiceStub(self._channel)
        logger.info(f"Opened gRPC channel to policy sidecar at {self._endpoint}")

    def load(self, policy_type: str, checkpoint: str, kwargs: dict[str, str]) -> str:
        """Construct the model client on the sidecar and return a session id."""
        self._ensure_channel()
        reply: inference_pb2.LoadReply = self._stub.Load(
            self._pb.LoadRequest(policy_type=policy_type, checkpoint=checkpoint, kwargs=kwargs),
            timeout=self._load_timeout_s,
        )
        if not reply.ok:
            raise RuntimeError(f"Sidecar Load failed: {reply.message}")
        return reply.session_id

    def reset(self, session_id: str) -> None:
        """(Re)initialize server-side policy state for the session."""
        self._ensure_channel()
        reply = self._stub.Reset(self._pb.ResetRequest(session_id=session_id), timeout=_SESSION_TIMEOUT_S)
        if not reply.ok:
            raise RuntimeError(f"Sidecar Reset failed: {reply.message}")

    def unload(self, session_id: str) -> None:
        """Drop the server-side session; the sidecar frees the GPU once its last session is gone."""
        self._ensure_channel()
        reply = self._stub.Unload(self._pb.UnloadRequest(session_id=session_id), timeout=_SESSION_TIMEOUT_S)
        if not reply.ok:
            raise RuntimeError(f"Sidecar Unload failed: {reply.message}")

    def unload_all(self) -> int:
        """Drop every session on the sidecar; returns the count dropped."""
        self._ensure_channel()
        reply: inference_pb2.UnloadAllReply = self._stub.UnloadAll(
            self._pb.UnloadAllRequest(), timeout=_UNLOAD_ALL_TIMEOUT_S
        )
        if not reply.ok:
            raise RuntimeError(f"Sidecar UnloadAll failed: {reply.message}")
        return reply.sessions_dropped

    def predict(self, session_id: str, obs: Observation) -> ActionChunk:
        """Send one observation and return the action chunk."""
        self._ensure_channel()
        req = self._pb.PredictRequest(session_id=session_id, instruction=obs.instruction)
        for key, arr in obs.state.items():
            to_named_array(arr, req.state[key])
        for name, image in obs.images.items():
            req.images.append(self._pb.CameraFrame(name=name, jpeg=encode_jpeg(image)))
        reply = self._stub.Predict(req, timeout=self._predict_timeout_s)
        if not reply.ok:
            raise RuntimeError(f"Sidecar Predict failed: {reply.message}")
        return ActionChunk(actions={key: from_named_array(pb) for key, pb in reply.action.items()})

    def close(self) -> None:
        """Close the gRPC channel."""
        if self._channel is not None:
            self._channel.close()
            self._channel = None
            self._stub = None

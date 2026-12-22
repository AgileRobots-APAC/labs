"""Conversions between numpy/JPEG and the protobuf wire types.

Kept separate from the transport so it can be unit-tested without a gRPC channel.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def to_named_array(arr: np.ndarray, pb: Any) -> Any:
    """Fill a ``NamedArray`` proto message from a numpy array."""
    # tobytes() is already C-order; ascontiguousarray would promote a 0-d array to shape (1,)
    pb.shape[:] = list(arr.shape)
    pb.dtype = str(arr.dtype)
    pb.data = arr.tobytes()
    return pb


def from_named_array(pb: Any) -> np.ndarray:
    """Reconstruct a numpy array from a ``NamedArray`` proto message."""
    return np.frombuffer(pb.data, dtype=np.dtype(pb.dtype)).reshape(tuple(pb.shape))


def encode_jpeg(image: np.ndarray) -> bytes:
    """Encode an ``HxWx3`` ``uint8`` RGB image to JPEG bytes."""
    import cv2

    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr)
    if not ok:
        raise ValueError("JPEG encode failed")
    return buf.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    """Decode JPEG bytes to an ``HxWx3`` ``uint8`` RGB image."""
    import cv2

    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("JPEG decode failed")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

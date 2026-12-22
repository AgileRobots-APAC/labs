"""Wire boundary: numpy/JPEG <-> the gRPC payload types.

The engine and the sidecars are separate images that never share Python objects —
they only agree on this serialization. These functions are deliberately channel-
free so the contract can be checked without a running gRPC server: a numpy array
must survive ``to_named_array``/``from_named_array`` byte-for-byte, and camera
frames must survive the JPEG hop.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from grpc_tools import protoc

from pipeline_wire import decode_jpeg, encode_jpeg, from_named_array, to_named_array

_PROTO_DIR = Path(__file__).parents[1] / "proto"


@pytest.fixture(scope="module")
def pb(tmp_path_factory: pytest.TempPathFactory) -> ModuleType:
    """The messages generated from the shipped proto, so the tests track the real contract."""
    out = tmp_path_factory.mktemp("stubs")
    rc = protoc.main(["protoc", f"-I{_PROTO_DIR}", f"--python_out={out}", str(_PROTO_DIR / "inference.proto")])
    assert rc == 0, "inference.proto failed to compile"
    sys.path.insert(0, str(out))
    try:
        return importlib.import_module("inference_pb2")
    finally:
        sys.path.remove(str(out))


@pytest.mark.parametrize(
    "arr",
    [
        np.arange(12, dtype=np.float32).reshape(3, 4),
        np.arange(24, dtype=np.int64).reshape(2, 3, 4)[:, ::2],  # non-contiguous view
        np.array(1.5, dtype=np.float64),  # 0-d scalar
    ],
)
def test_named_array_round_trips_through_serialized_bytes(pb: ModuleType, arr: np.ndarray) -> None:
    """An array reconstructs exactly after crossing the real ``NamedArray`` byte encoding."""
    wire = to_named_array(arr, pb.NamedArray()).SerializeToString()

    restored = from_named_array(pb.NamedArray.FromString(wire))

    assert restored.dtype == arr.dtype
    assert restored.shape == arr.shape
    np.testing.assert_array_equal(restored, arr)


def test_jpeg_round_trip_preserves_shape_and_channel_order() -> None:
    """Encode/decode returns an RGB uint8 frame of the same shape (lossy in value)."""
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[..., 0] = 255  # solid red — survives JPEG and proves R stays channel 0

    restored = decode_jpeg(encode_jpeg(image))

    assert restored.shape == image.shape
    assert restored.dtype == np.uint8
    assert restored[..., 0].mean() > restored[..., 2].mean()  # still red-dominant

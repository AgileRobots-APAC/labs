"""Writes small AV1 videos, optionally with frames no decoder accepts, as the dataset builder's encoder would."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import av
import numpy as np

FPS = 20
# libsvtav1's smallest frame
SIDE = 64
# an OBU size no packet can hold, which is what makes a frame undecodable rather than merely garbled
_OVERSIZED_OBU = b"\xff\xff\xff\x0f"


def write_av1_video(path: Path, frame_count: int, *, broken: Iterable[int] = ()) -> Path:
    """Encodes `frame_count` noise frames at `FPS` with libsvtav1, then breaks the frames at the `broken` indices."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libsvtav1", FPS, options={"g": "2", "crf": "30", "preset": "8"})
        assert isinstance(stream, av.VideoStream)
        stream.width, stream.height, stream.pix_fmt = SIDE, SIDE, "yuv420p"
        for _ in range(frame_count):
            image = rng.integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(stream.encode())

    # the first OBU's size field follows its one-byte header
    offsets: dict[int, int] = {}
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        assert video.time_base is not None
        for packet in container.demux(video):
            if packet.pts is not None and packet.pos is not None:
                offsets[round(float(packet.pts * video.time_base) * FPS)] = packet.pos + 1
    content = bytearray(path.read_bytes())
    for index in broken:
        content[offsets[index] : offsets[index] + len(_OVERSIZED_OBU)] = _OVERSIZED_OBU
    path.write_bytes(bytes(content))
    return path

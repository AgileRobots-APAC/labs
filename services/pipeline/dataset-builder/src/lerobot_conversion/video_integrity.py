"""Decodes every frame of a lerobot v3.0 dataset's videos to find the ones that do not decode.

libsvtav1 now and then writes a frame whose tile data no AV1 decoder accepts. Its file still remuxes, hashes and probes
cleanly, so only decoding finds it, and lerobot otherwise raises from a DataLoader worker whenever training first
samples that frame, hours into a run.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
from loguru import logger

# libdav1d threads its own decoding, so the files only share the pool to overlap their demuxing
_DECODE_WORKERS = 4


def local_undecodable_frames(dataset_dir: Path) -> Callable[[Sequence[str]], Mapping[str, Sequence[float]]]:
    """A `services.undecodable_frames.UndecodableFrameReader` decoding the dataset's video files under `dataset_dir`."""

    def read(paths: Sequence[str]) -> Mapping[str, Sequence[float]]:
        logger.info(f"Decoding every frame of {len(paths)} video files under {dataset_dir}")
        with ThreadPoolExecutor(max_workers=_DECODE_WORKERS) as pool:
            decoded = pool.map(lambda path: undecodable_frame_timestamps(dataset_dir / path), paths)
            return dict(zip(paths, decoded, strict=True))

    return read


def undecodable_frame_timestamps(video_file: Path) -> list[float]:
    """Presentation times, in seconds, of the first video stream's packets that yield no decoded frame."""
    # libdav1d decodes several frames at once, which is fast but can drop the frames in flight along with a broken
    # one, so only a file with failures pays for decoding it again one frame at a time
    return _missing_frames(video_file, one_at_a_time=False) and _missing_frames(video_file, one_at_a_time=True)


def _missing_frames(video_file: Path, *, one_at_a_time: bool) -> list[float]:
    try:
        container = av.open(str(video_file))
    except av.error.FFmpegError as error:
        raise ValueError(f"{video_file}: not a readable video: {error}") from error
    with container:
        stream = container.streams.video[0]
        if one_at_a_time:
            stream.codec_context.flags |= av.codec.context.Flags.low_delay
        packets: list[int] = []
        decoded: set[int | None] = set()
        for packet in container.demux(stream):
            # the trailing flush packet has no pts; decoding it drains the frames libdav1d still holds
            if packet.pts is not None:
                packets.append(packet.pts)
            try:
                decoded.update(frame.pts for frame in packet.decode())
            except av.error.FFmpegError:
                # frame-threaded libdav1d raises on a later packet than the broken one, so the broken frame is found
                # by the pts it never yields rather than by the packet that raised
                continue
        time_base = stream.time_base
    if time_base is None:
        raise ValueError(f"{video_file}: video stream has no time base")
    return [float(pts * time_base) for pts in packets if pts not in decoded]

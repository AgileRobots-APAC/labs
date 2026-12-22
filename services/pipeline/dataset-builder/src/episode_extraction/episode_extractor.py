"""Model-free stages 1-3: one MCAP episode read, decoded and resampled onto the contract's rate.

1. Read MCAP  — extract the cameras, state and action segments the policy contract declares.
2. Decode frames — decompress each video stream into per-frame images at the camera's declared
shape via VideoFrameExtractor, scaling to it where the contract enables resize.
3. Synchronize — resample all modalities to a common target-FPS grid via TemporalSynchronizer.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from episode_extraction.mcap_reader import EpisodeMCAPReader
from episode_extraction.policy_manifest import PolicyManifest
from episode_extraction.temporal_synchronizer import TemporalSynchronizer
from episode_extraction.video_frame_extractor import RGB_CHANNELS, VideoFrameExtractor
from models.compressed_video_info import CompressedVideoInfo
from models.episode_metadata import EpisodeMetadata
from models.extracted_mcap_data import ExtractedMcapData
from models.observation import Observation
from models.topic_statistics import TopicStatistics
from models.video_frame import VideoFrame

DEFAULT_TASK_NAME = "robot_demonstration"


@dataclass(frozen=True)
class ExtractedEpisode:
    """One episode's synchronized observations, in timeline order, with the task they demonstrate."""

    observations: list[Observation]
    task: str
    sync_stats: dict[str, Any]

    def metadata(self, episode_index: int, mcap_file: Path) -> EpisodeMetadata:
        """Describe the episode as recorded at ``episode_index`` of the built dataset."""
        start_ns = self.observations[0].timestamp_ns
        end_ns = self.observations[-1].timestamp_ns
        return EpisodeMetadata(
            episode_index=episode_index,
            frame_count=len(self.observations),
            duration_seconds=(end_ns - start_ns) / 1e9,
            start_timestamp_ns=start_ns,
            end_timestamp_ns=end_ns,
            tasks=[self.task],
            mcap_file=str(mcap_file),
            sync_stats=self.sync_stats,
        )


def read_task(metadata: dict[str, Any]) -> str:
    """The episode's task description from its MCAP metadata, or the default when none was recorded."""
    episode_context = metadata.get("episode_context")
    if not isinstance(episode_context, dict):
        return DEFAULT_TASK_NAME

    serialized_context = episode_context.get("data")
    if not isinstance(serialized_context, str):
        return DEFAULT_TASK_NAME

    try:
        decoded_context = json.loads(serialized_context)
    except json.JSONDecodeError as exc:
        logger.warning(f"Failed to decode episode_context metadata: {exc}")
        return DEFAULT_TASK_NAME

    task_description = decoded_context.get("task_description")
    if isinstance(task_description, str) and task_description.strip():
        return task_description.strip()

    return DEFAULT_TASK_NAME


class EpisodeExtractor:
    """Turn MCAP episodes into synchronized observations in the contract's layout."""

    def __init__(self, manifest: PolicyManifest, target_fps: int) -> None:
        """Initialize the extractor.

        Args:
            manifest: The policy contract, indexed for extraction
            target_fps: The rate every modality is resampled onto
        """
        # the timebase every other modality is resampled onto comes from a camera
        if not manifest.contract.cameras:
            raise ValueError("Policy contract declares no cameras")
        for camera in manifest.contract.cameras:
            if camera.channels != RGB_CHANNELS:
                raise ValueError(
                    f"Camera {camera.policy_key!r} declares {camera.channels} channels; "
                    f"only {RGB_CHANNELS}-channel video is supported"
                )

        self.manifest = manifest
        self.mcap_reader = EpisodeMCAPReader(manifest=manifest)
        self.frame_extractor = VideoFrameExtractor(target_fps)
        self.synchronizer = TemporalSynchronizer(target_fps)

    def extract(self, mcap_file: Path) -> ExtractedEpisode:
        """Read, decode and synchronize one episode.

        Args:
            mcap_file: Path to the processed episode's MCAP file

        Returns:
            The episode's synchronized observations and task
        """
        if not mcap_file.exists():
            raise FileNotFoundError(f"MCAP file not found: {mcap_file}")

        # Step 1: Extract data from MCAP
        extracted_data = self._extract_mcap_data(mcap_file)
        self._validate_extracted_data(extracted_data)

        # Step 2: Extract video frames
        videos = {
            policy_key: self._extract_video_frames(policy_key, extracted_data.video_stats[policy_key], compressed_video)
            for policy_key, compressed_video in extracted_data.compressed_videos.items()
        }

        # Step 3: Synchronize all modalities
        observations = self.synchronizer.synchronize_episode_data(videos, extracted_data)
        return ExtractedEpisode(
            observations=observations,
            task=read_task(extracted_data.metadata),
            sync_stats=self.synchronizer.calculate_synchronization_stats(observations),
        )

    def close(self) -> None:
        """Clean up the frame extractor's temporary files."""
        self.frame_extractor.close()

    def _extract_mcap_data(self, mcap_file: Path) -> ExtractedMcapData:
        """Extract data from MCAP file."""
        extracted_data = self.mcap_reader.extract_episode_data(mcap_file)

        logger.info("Extracted MCAP data:")
        logger.info(f"  Cameras: {list(extracted_data.compressed_videos.keys())}")
        logger.info(f"  State segments: {list(extracted_data.robot_states.keys())}")
        logger.info(f"  Action segments: {list(extracted_data.actions.keys())}")

        return extracted_data

    def _validate_extracted_data(self, extracted_data: ExtractedMcapData) -> None:
        """Reject an episode that cannot fill the vector layout the contract declares.

        A dataset's columns are fixed by the contract, so a segment with no recorded messages
        would silently shorten the flat state/action vectors of every frame.
        """
        missing = {
            "cameras": [
                key for key in self.manifest.contract.camera_keys if key not in extracted_data.compressed_videos
            ],
            "state": [key for key in self.manifest.contract.state_keys if key not in extracted_data.robot_states],
            "action": [key for key in self.manifest.contract.action_keys if key not in extracted_data.actions],
        }
        reported = [f"{label}: {', '.join(keys)}" for label, keys in missing.items() if keys]
        if reported:
            raise ValueError(
                "Episode is missing data for policy contract segments -> "
                + "; ".join(reported)
                + ". Check that the contract's topics match what data-recorder captured and data-processor encoded."
            )

    def _extract_video_frames(
        self,
        policy_key: str,
        video_stats: TopicStatistics,
        compressed_video: CompressedVideoInfo,
    ) -> list[VideoFrame]:
        """Extract video frames from CompressedVideo data at the camera's declared shape."""
        camera = self.manifest.camera_for(policy_key)
        logger.info(f"Extracting frames from camera: {policy_key} (shape: {camera.shape}, resize: {camera.resize})")

        try:
            return self.frame_extractor.extract_frames(
                compressed_video.data,
                video_stats.first_message_time_ns,
                video_stats.last_message_time_ns - video_stats.first_message_time_ns,
                (camera.height, camera.width),
                camera.resize,
            )
        except ValueError as error:
            # the extractor works on bare video bytes and cannot name the segment that declared them
            raise ValueError(f"Camera {policy_key!r}: {error}") from error

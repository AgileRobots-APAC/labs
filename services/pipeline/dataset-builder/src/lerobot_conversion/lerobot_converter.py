"""LeRobot Dataset Converter for MCAP CompressedVideo files.

Conversion pipeline (in order):
  1-3. Extract — episode_extraction's EpisodeExtractor reads, decodes and synchronizes each episode.
  4. Record — hand each synchronized frame to LeRobot's v3.0 dataset writer, which encodes the videos (again for any
     whose frames do not all decode), packs episodes into shared data/video files and computes the per-episode stats.
  5. Finalize — close the writer, then add GR00T's meta/modality.json from the contract.
"""

import json
from pathlib import Path
from typing import Any

from lerobot.configs.video import RGBEncoderConfig  # type: ignore[import-untyped]
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # type: ignore[import-untyped]
from loguru import logger
from pipeline_configs import CameraSegment

from episode_extraction.episode_extractor import EpisodeExtractor
from episode_extraction.policy_manifest import load_policy_manifest
from episode_extraction.recorded_episode import source_episode_id
from lerobot_conversion.episode_encoding import install_verified_encoding
from lerobot_conversion.lerobot_features import build_features, build_modality_config
from lerobot_conversion.lerobot_frames import LeRobotFrameBuilder
from models.build_result import BuildResult
from models.dataset_build_request import DatasetBuildRequest
from models.episode_metadata import EpisodeMetadata
from models.observation import Observation

ENCODE_PIX_FMT = "yuv420p"
# LeRobot stages each frame as a PNG before encoding; writing them off-thread keeps add_frame off the disk
IMAGE_WRITER_THREADS_PER_CAMERA = 4


def _video_encoder() -> RGBEncoderConfig:
    """Encoder settings mirroring data-processor's VideoEncoder, except GOP=2 for LeRobot's random frame access."""
    return RGBEncoderConfig(vcodec="libsvtav1", pix_fmt=ENCODE_PIX_FMT, g=2, crf=30, preset=8)


class LeRobotConverter:
    """Main converter for transforming MCAP files to LeRobot dataset format."""

    def __init__(
        self,
        output_dir: Path,
        policy_contract_path: Path,
        dataset_name: str = "robot_dataset",
        policy_type: str = "gr00t",
    ) -> None:
        """Initialize LeRobot converter.

        Args:
            output_dir: Output directory for the LeRobot dataset; must not exist yet
            policy_contract_path: Path to the policy contract YAML file
            dataset_name: Name of the dataset
            policy_type: Policy model the contract targets; gates modality.json generation
        """
        self.output_dir: Path = output_dir
        self.dataset_name: str = dataset_name
        self.policy_type: str = policy_type

        self.manifest = load_policy_manifest(policy_contract_path)
        self.contract = self.manifest.contract
        # the inference engine steps at this rate, so a dataset at any other rate would mistime every action
        self.target_fps: int = self.contract.policy.control_rate_hz

        # Validate the shapes of the contract's cameras before any MCAP is opened
        _validate_camera_shapes(self.contract.cameras)
        self.extractor = EpisodeExtractor(self.manifest, self.target_fps)

        logger.info(
            f"Loaded policy contract v{self.contract.version} from {policy_contract_path}: "
            f"{len(self.contract.cameras)} camera(s), state width {self.contract.state_width}, "
            f"action width {self.contract.action_width}"
        )

        self.frame_builder = LeRobotFrameBuilder(self.contract)
        # created last: it claims output_dir, which a failed validation above must leave untouched
        self.dataset = LeRobotDataset.create(
            repo_id=dataset_name,
            fps=self.target_fps,
            features={name: feature.to_dict() for name, feature in build_features(self.contract).items()},
            root=output_dir,
            use_videos=True,
            rgb_encoder=_video_encoder(),
            image_writer_threads=IMAGE_WRITER_THREADS_PER_CAMERA * len(self.contract.cameras),
        )
        install_verified_encoding(self.dataset.writer)

        logger.debug(f"LeRobotConverter initialized: {output_dir}")
        logger.debug(f"Target FPS: {self.target_fps}, Dataset: {dataset_name}")

    def convert_episode(self, mcap_file: Path) -> EpisodeMetadata:
        """Convert a single MCAP file into the next episode of the dataset.

        Does **not** finalize the dataset — call `finalize_dataset` once after
        all episodes have been converted.

        Args:
            mcap_file: Path to input MCAP file.

        Returns:
            The recorded episode's metadata.
        """
        episode_index = self.dataset.meta.total_episodes
        logger.info(f"Converting episode {episode_index}: {mcap_file}")

        try:
            episode = self.extractor.extract(mcap_file)
            self.record_episode(episode.observations, episode.task)
            logger.info(f"Episode {episode_index} converted successfully")
            return episode.metadata(episode_index, mcap_file)

        except Exception as e:
            logger.error(f"Failed to convert episode {episode_index} ({source_episode_id(mcap_file)}): {e}")
            raise

    def record_episode(self, observations: list[Observation], task: str) -> None:
        """Write synchronized observations as the dataset's next episode.

        Args:
            observations: Synchronized observations in timeline order, one per frame
            task: The episode's task description
        """
        if not observations:
            raise ValueError(f"No synchronized observations to record (episode {self.dataset.meta.total_episodes})")

        task_index = self._resolve_task_index(task)
        last_frame = len(observations) - 1
        for frame_index, observation in enumerate(observations):
            self.dataset.add_frame(
                self.frame_builder.build(
                    observation, is_last_frame=frame_index == last_frame, task=task, task_index=task_index
                )
            )
        # serial: a process pool would fork() past the image-writer threads; libsvtav1 threads each encode anyway
        self.dataset.save_episode(parallel_encoding=False)

        # annotations copy task_index into their own column, so it must be the index LeRobot recorded
        recorded_index = self.dataset.meta.get_task_index(task)
        if recorded_index != task_index:
            raise RuntimeError(f"LeRobot indexed task {task!r} as {recorded_index}, but its frames carry {task_index}")

    def _resolve_task_index(self, task: str) -> int:
        """Index LeRobot gives this task in meta/tasks.parquet: its existing one, else the next free one."""
        tasks = self.dataset.meta.tasks
        if tasks is None:
            return 0
        if task in tasks.index:
            return int(tasks.loc[task].task_index)
        return len(tasks)

    def finalize_dataset(self) -> dict[str, Path]:
        """Close the dataset writer and add the contract-derived metadata LeRobot does not write.

        Returns:
            Dictionary of the dataset's metadata file paths.
        """
        logger.info("Finalizing LeRobot dataset...")

        self.dataset.finalize()
        for camera in self.contract.cameras:
            _check_camera_geometry(camera, self.dataset.meta.features[camera.dataset_feature_name].get("info", {}))

        meta_dir = self.output_dir / "meta"
        metadata_files = {
            "info": meta_dir / "info.json",
            "stats": meta_dir / "stats.json",
            "tasks": meta_dir / "tasks.parquet",
            "episodes": meta_dir / "episodes",
        }
        # modality.json is a GR00T-specific input file; other policies read features straight from info.json
        if self.policy_type == "gr00t":
            metadata_files["modality"] = meta_dir / "modality.json"
            metadata_files["modality"].write_text(json.dumps(build_modality_config(self.contract).to_dict(), indent=2))

        logger.info(
            f"Dataset finalized: {self.dataset.meta.total_episodes} episode(s), "
            f"{self.dataset.meta.total_frames} frame(s)"
        )
        logger.info("Generated metadata files:")
        for file_type, file_path in metadata_files.items():
            logger.info(f"  {file_type}: {file_path}")
        return metadata_files

    def close(self) -> None:
        """Clean up resources."""
        try:
            self.extractor.close()
        finally:
            # idempotent; on a failed build it still stops the image-writer threads
            self.dataset.finalize()

        logger.info("LeRobotConverter closed")


def convert_mcaps_to_lerobot(request: DatasetBuildRequest) -> BuildResult:
    """Convert one or more MCAP files into a single LeRobot dataset.

    Args:
        request: Build input; each MCAP file becomes one episode, in order, and the output directory must not exist yet

    Returns:
        The recorded episodes and the LeRobot layout version they were written in
    """
    if not request.mcap_files:
        raise ValueError("No MCAP files were provided; cannot build a dataset.")

    converter = LeRobotConverter(
        request.output_dir,
        request.policy_contract_path,
        request.dataset_name,
        request.policy_type,
    )

    try:
        episode_metadata = tuple(converter.convert_episode(Path(mcap_file)) for mcap_file in request.mcap_files)
        metadata_files = converter.finalize_dataset()

        return BuildResult(
            episode_metadata=episode_metadata,
            format="lerobot",
            format_version=_read_codebase_version(metadata_files["info"]),
        )
    finally:
        # a cleanup failure must neither replace a conversion error nor fail an already finalized dataset
        try:
            converter.close()
        except Exception:
            logger.exception("Failed to close the converter")


def _read_codebase_version(info_path: Path) -> str:
    return str(json.loads(info_path.read_text())["codebase_version"])


def _validate_camera_shapes(cameras: tuple[CameraSegment, ...]) -> None:
    """Reject declared geometry the LeRobot video encoder cannot produce."""
    for camera in cameras:
        # ``yuv420p`` even-dimension requirement
        if camera.height % 2 or camera.width % 2:
            raise ValueError(
                f"Camera {camera.policy_key!r} declares odd shape {camera.width}x{camera.height}; "
                f"{ENCODE_PIX_FMT} requires even width and height"
            )


def _check_camera_geometry(camera: CameraSegment, video_info: dict[str, Any]) -> None:
    """Assert the encoded episode video carries the geometry the policy will be served at."""
    encoded = (video_info.get("video.height"), video_info.get("video.width"), video_info.get("video.channels"))
    if encoded == (camera.height, camera.width, camera.channels):
        return

    raise ValueError(
        f"Camera {camera.policy_key!r} frames were written at {list(camera.shape)} but the encoded "
        f"video is {list(encoded)}"
    )

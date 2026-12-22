from __future__ import annotations

from typing import Any

from pipeline_artifacts.dataset_structure import DatasetInventory, EpisodeMeta
from pipeline_configs import PolicyContract

from services.dataset_import import import_violations, manifest_episodes, source_episode_ids

CONTRACT_DATA: dict[str, Any] = {
    "version": 1,
    "policy": {"control_rate_hz": 20, "dtype": "float32"},
    "action_buffer": {"chunk_size": 16, "overlap": 8},
    "cameras": [{"policy_key": "head", "topic": "/head/camera/color/image_raw", "shape": [48, 64, 3], "resize": True}],
    "state": [
        {
            "policy_key": "arm",
            "topic": "/arm/joint_states",
            "message_type": "sensor_msgs/JointState",
            "field": "position",
            "element_names": ["joint1", "joint2"],
        }
    ],
    "action": [
        {
            "policy_key": "arm",
            "topic": "/follower/joint_states",
            "message_type": "sensor_msgs/JointState",
            "field": "position",
            "element_names": ["joint1", "joint2"],
        }
    ],
}


def _contract(**overrides: object) -> PolicyContract:
    return PolicyContract.model_validate(CONTRACT_DATA | overrides)


def _info(**overrides: object) -> dict[str, Any]:
    info: dict[str, Any] = {
        "codebase_version": "v3.0",
        "fps": 20,
        "total_episodes": 1,
        "total_frames": 5,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [2]},
            "action": {"dtype": "float32", "shape": [2]},
            "observation.images.head": {
                "dtype": "video",
                "shape": [48, 64, 3],
                "info": {"video.height": 48, "video.width": 64, "video.channels": 3},
            },
        },
    }
    return info | overrides


def _inventory(**info_overrides: object) -> DatasetInventory:
    video = {"observation.images.head": (0, 0)}
    return DatasetInventory(
        episodes=(EpisodeMeta(index=0, task="pick", length=5, data_file=(0, 0), video_files=video),),
        info=_info(**info_overrides),
        stats={
            "observation.state": {"mean": [0.0, 0.0], "std": [1.0, 1.0], "min": [-1.0, -1.0], "max": [1.0, 1.0]},
            "action": {"mean": [0.0, 0.0], "std": [1.0, 1.0], "min": [-1.0, -1.0], "max": [1.0, 1.0]},
        },
        files={
            "data/chunk-000/file-000.parquet": 10,
            "videos/observation.images.head/chunk-000/file-000.mp4": 20,
        },
    )


MODALITY = {
    "state": {"arm": {"start": 0, "end": 2}},
    "action": {"arm": {"start": 0, "end": 2}},
    "video": {"head": {"original_key": "observation.images.head"}},
    "annotation": {},
}


class TestImportViolations:
    def test_a_matching_contract_and_dataset_has_no_violations(self) -> None:
        assert import_violations(_contract(), _inventory(), None, codebase_version="v3.0") == []

    def test_a_matching_contract_with_modality_json_has_no_violations(self) -> None:
        assert import_violations(_contract(), _inventory(), MODALITY, codebase_version="v3.0") == []

    def test_missing_info_json_is_named_without_touching_anything_else(self) -> None:
        inventory = DatasetInventory(episodes=())

        assert import_violations(_contract(), inventory, None, codebase_version="v3.0") == ["meta/info.json: missing"]

    def test_an_fps_mismatch_names_both_values(self) -> None:
        violations = import_violations(_contract(), _inventory(fps=30), None, codebase_version="v3.0")

        assert any("fps" in v and "20" in v and "30" in v for v in violations)

    def test_a_camera_missing_from_the_dataset_is_named(self) -> None:
        info = _info()
        del info["features"]["observation.images.head"]
        inventory = _inventory(features=info["features"])

        violations = import_violations(_contract(), inventory, None, codebase_version="v3.0")

        assert any("head" in v and "observation.images.head" in v for v in violations)

    def test_a_camera_shape_mismatch_names_both_shapes(self) -> None:
        info = _info()
        info["features"]["observation.images.head"]["shape"] = [96, 128, 3]
        inventory = _inventory(features=info["features"])

        violations = import_violations(_contract(), inventory, None, codebase_version="v3.0")

        assert any("[48, 64, 3]" in v and "[96, 128, 3]" in v for v in violations)

    def test_a_non_video_camera_feature_is_named(self) -> None:
        info = _info()
        info["features"]["observation.images.head"]["dtype"] = "float32"
        inventory = _inventory(features=info["features"])

        violations = import_violations(_contract(), inventory, None, codebase_version="v3.0")

        assert any("head" in v and "float32" in v for v in violations)

    def test_a_state_width_mismatch_names_both_widths(self) -> None:
        info = _info()
        info["features"]["observation.state"]["shape"] = [3]
        inventory = _inventory(features=info["features"])

        violations = import_violations(_contract(), inventory, None, codebase_version="v3.0")

        assert any("state width" in v and "2" in v and "3" in v for v in violations)

    def test_an_action_width_mismatch_names_both_widths(self) -> None:
        info = _info()
        info["features"]["action"]["shape"] = [5]
        inventory = _inventory(features=info["features"])

        violations = import_violations(_contract(), inventory, None, codebase_version="v3.0")

        assert any("action width" in v and "2" in v and "5" in v for v in violations)

    def test_a_segment_span_mismatch_in_modality_json_is_named(self) -> None:
        modality = {**MODALITY, "state": {"arm": {"start": 0, "end": 1}}}

        violations = import_violations(_contract(), _inventory(), modality, codebase_version="v3.0")

        assert any("state segments" in v for v in violations)

    def test_a_structural_defect_from_the_v3_check_is_still_surfaced(self) -> None:
        violations = import_violations(_contract(), _inventory(codebase_version="v2.1"), None, codebase_version="v3.0")

        assert any("codebase_version" in v for v in violations)


class TestManifestEpisodesAndSourceIds:
    def test_episodes_are_mapped_from_the_inventory_in_index_order(self) -> None:
        inventory = _inventory()

        episodes = manifest_episodes(inventory)

        assert [(e.index, e.task, e.length) for e in episodes] == [(0, "pick", 5)]

    def test_source_episode_ids_are_the_lerobot_episode_indices(self) -> None:
        inventory = _inventory()

        assert source_episode_ids(inventory) == ("0",)

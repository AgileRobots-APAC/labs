from __future__ import annotations

import io

import pytest
from botocore.exceptions import ClientError
from lerobot_fixture import CAMERA, CONTRACT, dataset_files, episodes_parquet, write_dataset, write_episodes
from manifest_fixture import dataset_manifest, write_manifested_dataset
from pipeline_artifacts.dataset_structure import DatasetInventory, EpisodeMeta, dataset_violations
from pipeline_artifacts.manifest import manifest_digest, serialize_manifest

from training.adapters.dataset_routing import RoutedDatasetInventory
from training.adapters.local_dataset import LocalDatasetInventory, LocalDatasetLister
from training.adapters.s3_dataset import S3DatasetInventory, S3DatasetLister
from training.application.errors import DatasetSourceUnavailable, PreflightError


def test_local_inventory_reads_every_episode_file_in_index_order(tmp_path) -> None:
    dataset = tmp_path / "boxes"
    write_episodes(dataset, "file-001.parquet", episodes_parquet(["place"], [7], first_index=2))
    write_episodes(dataset, "file-000.parquet", episodes_parquet(["pick", "place"], [5, 6]))

    inventory = LocalDatasetInventory(tmp_path).read("local:boxes")

    assert [(episode.index, episode.task, episode.length) for episode in inventory.episodes] == [
        (0, "pick", 5),
        (1, "place", 6),
        (2, "place", 7),
    ]


def test_local_inventory_rejects_a_dataset_without_episode_metadata(tmp_path) -> None:
    (tmp_path / "boxes" / "meta").mkdir(parents=True)

    with pytest.raises(PreflightError, match=r"no episode metadata under .*boxes/meta/episodes"):
        LocalDatasetInventory(tmp_path).read("local:boxes")


class FakeS3Client:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self._objects = objects

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        prefix = str(kwargs["Prefix"])
        keys = [key for key in sorted(self._objects) if key.startswith(prefix)]
        # one key per page, so pagination is exercised
        start = int(str(kwargs.get("ContinuationToken", "0")))
        page = {"Contents": [{"Key": key, "Size": len(self._objects[key])} for key in keys[start : start + 1]]}
        return page | ({"NextContinuationToken": str(start + 1)} if start + 1 < len(keys) else {})

    def get_object(self, **kwargs: object) -> dict[str, object]:
        key = str(kwargs["Key"])
        if key not in self._objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "not found"}}, "GetObject")
        return {"Body": io.BytesIO(self._objects[key])}


def test_s3_inventory_reads_episode_metadata_below_the_dataset_prefix() -> None:
    client = FakeS3Client(
        {"datasets/v1/meta/episodes/chunk-000/file-000.parquet": episodes_parquet(["pick", "pick"], [3, 4])}
    )

    inventory = S3DatasetInventory(client).read("s3:bucket/datasets/v1")

    assert [episode.index for episode in inventory.episodes] == [0, 1]
    assert (inventory.episodes[1].task, inventory.episodes[1].length) == ("pick", 4)


def test_s3_inventory_rejects_a_dataset_without_episode_metadata() -> None:
    with pytest.raises(PreflightError, match="no episode metadata under s3://bucket/datasets/v1/meta/episodes"):
        S3DatasetInventory(FakeS3Client({})).read("s3:bucket/datasets/v1")


class StaticInventory:
    def read(self, dataset_uri: str) -> DatasetInventory:
        return DatasetInventory(episodes=(EpisodeMeta(index=0, task=dataset_uri, length=1),))


def test_routed_inventory_dispatches_by_scheme_and_names_an_unsupported_one() -> None:
    routed = RoutedDatasetInventory({"local": StaticInventory()})

    assert routed.read("local:boxes").episodes[0].task == "local:boxes"
    with pytest.raises(PreflightError, match="cannot inspect dataset s3:bucket/x: no reader for scheme s3"):
        routed.read("s3:bucket/x")


def test_local_and_s3_inventories_describe_the_same_dataset_identically(tmp_path) -> None:
    files = dataset_files(["pick", "place"], [5, 6])
    write_dataset(tmp_path / "boxes", files)
    client = FakeS3Client({f"datasets/boxes/{relative}": content for relative, content in files.items()})

    local = LocalDatasetInventory(tmp_path).read("local:boxes")
    remote = S3DatasetInventory(client).read("s3:bucket/datasets/boxes")

    assert local == remote
    assert local.episodes[1] == EpisodeMeta(
        index=1, task="place", length=6, data_file=(0, 0), video_files={CAMERA: (0, 0)}
    )
    assert local.files == {"data/chunk-000/file-000.parquet": 7, f"videos/{CAMERA}/chunk-000/file-000.mp4": 3}
    assert local.info is not None and local.info["total_frames"] == 11
    assert local.stats is not None and set(local.stats) == {"observation.state", "action"}


def test_a_well_formed_fixture_dataset_passes_the_structural_check(tmp_path) -> None:
    write_dataset(tmp_path / "boxes", dataset_files(["pick", "place"], [5, 6]))

    inventory = LocalDatasetInventory(tmp_path).read("local:boxes")

    assert dataset_violations(inventory, CONTRACT, codebase_version="v3.0") == []


def test_missing_metadata_files_are_left_for_the_structural_check_to_name(tmp_path) -> None:
    files = dataset_files(["pick"], [5])
    del files["meta/info.json"], files["meta/stats.json"]
    write_dataset(tmp_path / "boxes", files)

    inventory = LocalDatasetInventory(tmp_path).read("local:boxes")

    assert (inventory.info, inventory.stats) == (None, None)


def test_local_lister_reads_info_per_dataset_and_reports_what_it_cannot(tmp_path) -> None:
    (tmp_path / "pick" / "meta").mkdir(parents=True)
    (tmp_path / "pick" / "meta" / "info.json").write_text('{"codebase_version": "v3.0", "total_episodes": 416}')
    (tmp_path / "half-built").mkdir()
    (tmp_path / ".staged").mkdir()

    entries = LocalDatasetLister(tmp_path).entries()

    assert [(entry.uri, entry.codebase_version, entry.episodes, entry.problem) for entry in entries] == [
        ("local:half-built", None, None, "meta/info.json: missing"),
        ("local:pick", "v3.0", 416, None),
    ]
    assert entries[1].backends == ("local",)


def test_local_lister_pins_a_manifested_dataset_and_names_its_producer(tmp_path) -> None:
    manifest = write_manifested_dataset(tmp_path / "pick")
    (tmp_path / "pick" / "meta" / "info.json").write_text('{"codebase_version": "v3.0", "total_episodes": 1}')
    (tmp_path / "hand-converted" / "meta").mkdir(parents=True)
    (tmp_path / "hand-converted" / "meta" / "info.json").write_text('{"codebase_version": "v3.0"}')

    entries = LocalDatasetLister(tmp_path).entries()

    assert [(entry.uri, entry.manifest_digest, entry.producer, entry.problem) for entry in entries] == [
        ("local:hand-converted", None, None, None),
        ("local:pick", manifest_digest(manifest), "dataset-builder", None),
    ]


def test_local_lister_reports_an_unreadable_manifest_as_a_problem(tmp_path) -> None:
    (tmp_path / "pick" / "meta").mkdir(parents=True)
    (tmp_path / "pick" / "meta" / "info.json").write_text('{"codebase_version": "v3.0"}')
    (tmp_path / "pick" / ".labs-manifest.json").write_text("{}")

    [entry] = LocalDatasetLister(tmp_path).entries()

    assert entry.manifest_digest is None
    assert entry.problem is not None and entry.problem.startswith(".labs-manifest.json: invalid")


def test_local_lister_reports_a_missing_root_as_unavailable(tmp_path) -> None:
    with pytest.raises(DatasetSourceUnavailable, match="cannot list"):
        LocalDatasetLister(tmp_path / "absent").entries()


class DelimitedS3Client(FakeS3Client):
    def __init__(self, objects: dict[str, bytes], *, denied: bool = False) -> None:
        super().__init__(objects)
        self._denied = denied

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
        if self._denied:
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "ListObjectsV2")
        prefix = str(kwargs["Prefix"])
        keys = [key for key in sorted(self._objects) if key.startswith(prefix)]
        if kwargs.get("Delimiter") != "/":
            return {"Contents": [{"Key": key, "Size": 0} for key in keys[: int(str(kwargs.get("MaxKeys", 1000)))]]}
        children = sorted({prefix + key.removeprefix(prefix).split("/", 1)[0] + "/" for key in keys})
        return {"CommonPrefixes": [{"Prefix": child} for child in children]}


def test_s3_lister_lists_staged_versions_and_flags_an_incomplete_one() -> None:
    client = DelimitedS3Client(
        {
            "datasets/pick-v1/.stage_complete": b"",
            "datasets/pick-v1/meta/info.json": b'{"codebase_version": "v3.0", "total_episodes": 12}',
            "datasets/pick-v2/meta/info.json": b"{}",
        }
    )

    entries = S3DatasetLister(client, "s3:bucket/datasets").entries()

    assert [(entry.uri, entry.episodes, entry.problem) for entry in entries] == [
        ("s3:bucket/datasets/pick-v1", 12, None),
        ("s3:bucket/datasets/pick-v2", None, "staging incomplete: no .stage_complete"),
    ]
    assert entries[0].backends == ("local", "aws_batch")
    assert entries[0].manifest_digest is None


def test_s3_lister_pins_a_staged_version_by_its_manifest() -> None:
    manifest = dataset_manifest()
    client = DelimitedS3Client(
        {
            "datasets/pick-v1/.stage_complete": b"",
            "datasets/pick-v1/.labs-manifest.json": serialize_manifest(manifest),
            "datasets/pick-v1/meta/info.json": b'{"codebase_version": "v3.0", "total_episodes": 1}',
        }
    )

    [entry] = S3DatasetLister(client, "s3:bucket/datasets").entries()

    assert (entry.manifest_digest, entry.producer, entry.problem) == (
        manifest_digest(manifest),
        "dataset-builder",
        None,
    )


def test_s3_lister_reports_a_denied_listing_as_unavailable() -> None:
    with pytest.raises(DatasetSourceUnavailable, match=r"s3://bucket/datasets/.*AccessDenied"):
        S3DatasetLister(DelimitedS3Client({}, denied=True), "s3:bucket/datasets").entries()

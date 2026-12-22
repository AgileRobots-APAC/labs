import io
import json

import pytest
from botocore.exceptions import ClientError

from training.adapters.dataset_routing import RoutedDatasetStats
from training.adapters.local_dataset import LocalDatasetStats
from training.adapters.s3_dataset import S3DatasetStats
from training.application.errors import PreflightError


class FakeS3Client:
    def __init__(self, objects: dict[tuple[str, str], bytes]) -> None:
        self._objects = objects

    def get_object(self, **kwargs: object) -> dict[str, object]:
        key = (str(kwargs["Bucket"]), str(kwargs["Key"]))
        if key not in self._objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "not found"}}, "GetObject")
        return {"Body": io.BytesIO(self._objects[key])}


def test_stats_detects_genuine_quantile_stats_in_s3() -> None:
    content = {
        "observation.state": {"q01": [-1.0], "q99": [1.0]},
        "action": {"q01": [-0.5], "q99": [0.5]},
    }
    client = FakeS3Client({("bucket", "datasets/v1/meta/stats.json"): json.dumps(content).encode()})

    assert S3DatasetStats(client).has_quantile_stats("s3:bucket/datasets/v1") is True


def test_stats_rejects_placeholder_quantile_stats_in_s3() -> None:
    content = {
        "observation.state": {"q01": [0.0], "q99": [0.0]},
        "action": {"q01": [0.0], "q99": [0.0]},
    }
    client = FakeS3Client({("bucket", "datasets/v1/meta/stats.json"): json.dumps(content).encode()})

    assert S3DatasetStats(client).has_quantile_stats("s3:bucket/datasets/v1") is False


def test_stats_treats_missing_stats_object_as_no_quantile_stats() -> None:
    assert S3DatasetStats(FakeS3Client({})).has_quantile_stats("s3:bucket/datasets/v1") is False


def test_stats_treats_non_s3_scheme_as_no_quantile_stats() -> None:
    assert S3DatasetStats(FakeS3Client({})).has_quantile_stats("local:test-dataset") is False


def test_routed_stats_read_an_s3_dataset_from_s3_and_name_an_unsupported_scheme(tmp_path) -> None:
    stats = {
        "observation.state": {"q01": [0.0], "q99": [1.0]},
        "action": {"q01": [0.0], "q99": [1.0]},
    }
    client = FakeS3Client({("bucket", "datasets/v1/meta/stats.json"): json.dumps(stats).encode()})
    routed = RoutedDatasetStats({"local": LocalDatasetStats(tmp_path), "s3": S3DatasetStats(client)})

    assert routed.has_quantile_stats("s3:bucket/datasets/v1") is True
    assert routed.has_quantile_stats("local:missing") is False
    with pytest.raises(PreflightError, match="no reader for scheme hub"):
        routed.has_quantile_stats("hub:org/repo")

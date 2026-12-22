from __future__ import annotations

import json
from typing import Any, Protocol, cast

from botocore.exceptions import BotoCoreError, ClientError  # type: ignore[import-untyped]
from pipeline_artifacts.dataset_reader import (
    EPISODES_DIRECTORY,
    INFO,
    STATS,
    DatasetStructureError,
    read_episodes,
    read_json,
)
from pipeline_artifacts.dataset_structure import CONTENT_DIRECTORIES, DatasetInventory
from pipeline_artifacts.manifest import MANIFEST_FILENAME, STAGE_COMPLETE_MARKER
from pipeline_artifacts.refs import parse_ref

from training.adapters.dataset_stats import has_genuine_quantile_stats
from training.adapters.lerobot_metadata import dataset_entry
from training.application.catalog import DatasetEntry
from training.application.dataset_manifest import verified_dataset
from training.application.errors import DatasetSourceUnavailable, PreflightError
from training.application.ports import ManifestedDataset


class S3ObjectClient(Protocol):
    def get_object(self, **kwargs: object) -> dict[str, Any]: ...


class S3InventoryClient(S3ObjectClient, Protocol):
    def list_objects_v2(self, **kwargs: object) -> dict[str, Any]: ...


class S3DatasetStats:
    def __init__(self, client: S3ObjectClient) -> None:
        self._client = client

    def has_quantile_stats(self, dataset_uri: str) -> bool:
        try:
            bucket, prefix = self._bucket_and_prefix(dataset_uri)
        except PreflightError:
            return False
        key = f"{prefix}/meta/stats.json"
        try:
            body = self._client.get_object(Bucket=bucket, Key=key)["Body"].read()
            content = json.loads(body)
        except (ClientError, json.JSONDecodeError):
            return False
        return has_genuine_quantile_stats(content)

    @staticmethod
    def _bucket_and_prefix(dataset_uri: str) -> tuple[str, str]:
        return _bucket_and_prefix(dataset_uri, "read stats of")


class S3DatasetInventory:
    """One paginated listing plus the small metadata objects; data and video objects are never downloaded."""

    def __init__(self, client: S3InventoryClient) -> None:
        self._client = client

    def read(self, dataset_uri: str) -> DatasetInventory:
        bucket, prefix = _bucket_and_prefix(dataset_uri, "inspect")
        sizes = _list_sizes(self._client, bucket, f"{prefix}/")
        episode_keys = sorted(
            key for key in sizes if key.startswith(f"{EPISODES_DIRECTORY}/") and key.endswith(".parquet")
        )
        if not episode_keys:
            raise PreflightError(
                f"dataset {dataset_uri} has no episode metadata under s3://{bucket}/{prefix}/{EPISODES_DIRECTORY}/"
            )
        try:
            return DatasetInventory(
                episodes=read_episodes(self._get(bucket, f"{prefix}/{key}") for key in episode_keys),
                info=read_json(self._get(bucket, f"{prefix}/{INFO}") if INFO in sizes else None, INFO),
                stats=read_json(self._get(bucket, f"{prefix}/{STATS}") if STATS in sizes else None, STATS),
                files={key: size for key, size in sizes.items() if key.split("/", 1)[0] in CONTENT_DIRECTORIES},
            )
        except DatasetStructureError as error:
            raise PreflightError(str(error)) from error

    def _get(self, bucket: str, key: str) -> bytes:
        return _read_object(self._client, bucket, key)


class S3DatasetManifests:
    def __init__(self, client: S3InventoryClient) -> None:
        self._client = client

    def read(self, dataset_uri: str) -> ManifestedDataset:
        bucket, prefix = _bucket_and_prefix(dataset_uri, "inspect")
        sizes = _list_sizes(self._client, bucket, f"{prefix}/")
        key = f"{prefix}/{MANIFEST_FILENAME}"
        raw_manifest = _read_object(self._client, bucket, key) if MANIFEST_FILENAME in sizes else None
        return verified_dataset(dataset_uri, raw_manifest, sizes)


class S3DatasetLister:
    """Lists the versions scripts/stage-inputs.sh staged under one prefix, reading only info.json and the manifest"""

    # Local execution stages s3: datasets itself
    _BACKENDS = ("local", "aws_batch")

    def __init__(self, client: S3InventoryClient, datasets_ref: str) -> None:
        self._client = client
        self._bucket, self._prefix = _bucket_and_prefix(datasets_ref, "list")

    def entries(self) -> list[DatasetEntry]:
        root = f"s3://{self._bucket}/{self._prefix}/"
        try:
            versions = self._versions()
            return [self._entry(version) for version in versions]
        except (BotoCoreError, ClientError) as error:
            raise DatasetSourceUnavailable(f"cannot list {root}: {error}") from error

    def _versions(self) -> list[str]:
        versions: list[str] = []
        arguments: dict[str, object] = {"Bucket": self._bucket, "Prefix": f"{self._prefix}/", "Delimiter": "/"}
        while True:
            response = self._client.list_objects_v2(**arguments)
            versions += [str(item["Prefix"]).rstrip("/") for item in response.get("CommonPrefixes", [])]
            token = response.get("NextContinuationToken")
            if token is None:
                return sorted(versions)
            arguments["ContinuationToken"] = token

    def _entry(self, version: str) -> DatasetEntry:
        uri = f"s3:{self._bucket}/{version}"
        marker = self._client.list_objects_v2(
            Bucket=self._bucket, Prefix=f"{version}/{STAGE_COMPLETE_MARKER}", MaxKeys=1
        )
        if not marker.get("Contents"):
            return DatasetEntry(
                uri=uri, backends=self._BACKENDS, problem=f"staging incomplete: no {STAGE_COMPLETE_MARKER}"
            )
        try:
            info = self._client.get_object(Bucket=self._bucket, Key=f"{version}/{INFO}")["Body"].read()
        except ClientError as error:
            return DatasetEntry(uri=uri, backends=self._BACKENDS, problem=f"{INFO}: {error}")
        try:
            manifest = self._optional_object(f"{version}/{MANIFEST_FILENAME}")
        except ClientError as error:
            return DatasetEntry(uri=uri, backends=self._BACKENDS, problem=f"{MANIFEST_FILENAME}: {error}")
        return dataset_entry(uri, self._BACKENDS, info, manifest)

    def _optional_object(self, key: str) -> bytes | None:
        try:
            return cast(bytes, self._client.get_object(Bucket=self._bucket, Key=key)["Body"].read())
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") == "NoSuchKey":
                return None
            raise


def _list_sizes(client: S3InventoryClient, bucket: str, prefix: str) -> dict[str, int]:
    sizes: dict[str, int] = {}
    arguments: dict[str, object] = {"Bucket": bucket, "Prefix": prefix}
    while True:
        try:
            response = client.list_objects_v2(**arguments)
        except ClientError as error:
            raise PreflightError(f"cannot list dataset s3://{bucket}/{prefix}: {error}") from error
        for item in response.get("Contents", []):
            sizes[str(item["Key"]).removeprefix(prefix)] = int(item["Size"])
        token = response.get("NextContinuationToken")
        if token is None:
            return sizes
        arguments["ContinuationToken"] = token


def _read_object(client: S3ObjectClient, bucket: str, key: str) -> bytes:
    try:
        return cast(bytes, client.get_object(Bucket=bucket, Key=key)["Body"].read())
    except ClientError as error:
        raise PreflightError(f"cannot read dataset metadata s3://{bucket}/{key}: {error}") from error


def _bucket_and_prefix(dataset_uri: str, action: str) -> tuple[str, str]:
    ref = parse_ref(dataset_uri)
    bucket, separator, prefix = ref.value.partition("/")
    if ref.scheme != "s3" or not separator or not bucket or not prefix:
        raise PreflightError(f"cannot {action} dataset {dataset_uri!r}: expected s3:bucket/prefix")
    return bucket, prefix.rstrip("/")

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol, cast


class S3ListClient(Protocol):
    def list_objects_v2(self, **kwargs: object) -> dict[str, Any]: ...


def list_s3_keys(client: S3ListClient, bucket: str, prefix: str) -> list[str]:
    return [str(item["Key"]) for item in _list_objects(client, bucket, prefix)]


def list_s3_sizes(client: S3ListClient, bucket: str, prefix: str) -> dict[str, int]:
    return {str(item["Key"]): int(item["Size"]) for item in _list_objects(client, bucket, prefix)}


def _list_objects(client: S3ListClient, bucket: str, prefix: str) -> Iterator[dict[str, Any]]:
    continuation_token: str | None = None
    while True:
        arguments: dict[str, object] = {"Bucket": bucket, "Prefix": prefix}
        if continuation_token is not None:
            arguments["ContinuationToken"] = continuation_token
        response = client.list_objects_v2(**arguments)
        yield from response.get("Contents", [])
        continuation_token = cast(str | None, response.get("NextContinuationToken"))
        if continuation_token is None:
            return

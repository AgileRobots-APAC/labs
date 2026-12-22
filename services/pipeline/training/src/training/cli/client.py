from __future__ import annotations

from typing import cast

import httpx

from training.cli.ports import JsonObject, JsonValue


class TrainingApiError(RuntimeError):
    pass


class HttpTrainingClient:
    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def submit(self, request: dict[str, object]) -> JsonValue:
        return self._post("/training/jobs", request)

    def submit_local(self, request: dict[str, object], *, dry_run: bool = False) -> JsonValue:
        suffix = "/dry-run" if dry_run else ""
        return self._post(f"/training/jobs/local{suffix}", request)

    def submit_s3(self, request: dict[str, object], *, dry_run: bool = False) -> JsonValue:
        suffix = "/dry-run" if dry_run else ""
        return self._post(f"/training/jobs/s3{suffix}", request)

    def list_jobs(
        self,
        state: str | None = None,
        recipe: str | None = None,
        backend: str | None = None,
    ) -> JsonValue:
        params = {key: value for key, value in {"state": state, "recipe": recipe, "backend": backend}.items() if value}
        response = self._client.get("/training/jobs", params=params)
        _raise_for_status(response)
        return cast(JsonValue, response.json())

    def get_job(self, job_id: str) -> JsonObject:
        response = self._client.get(f"/training/jobs/{job_id}")
        _raise_for_status(response)
        return cast(JsonObject, response.json())

    def logs(self, job_id: str, cursor: str | None = None) -> JsonValue:
        response = self._client.get(f"/training/jobs/{job_id}/logs", params={"cursor": cursor} if cursor else {})
        _raise_for_status(response)
        return cast(JsonValue, response.json())

    def progress(self, job_id: str) -> JsonValue:
        return self._get(f"/training/jobs/{job_id}/progress")

    def datasets(self) -> JsonObject:
        return cast(JsonObject, self._get("/training/datasets"))

    def artifacts(self) -> JsonObject:
        return cast(JsonObject, self._get("/training/artifacts"))

    def cancel(self, job_id: str) -> JsonValue:
        response = self._client.post(f"/training/jobs/{job_id}/cancel")
        _raise_for_status(response)
        return cast(JsonValue, response.json())

    def list_models(self) -> JsonValue:
        return self._get("/training/models")

    def model_status(self, recipe_id: str) -> JsonValue:
        return self._get(f"/training/models/{recipe_id}")

    def stage_model(self, recipe_id: str) -> JsonValue:
        response = self._client.post(f"/training/models/{recipe_id}/stage")
        _raise_for_status(response)
        return cast(JsonValue, response.json())

    def health(self) -> JsonObject:
        return cast(JsonObject, self._get("/health"))

    def _get(self, path: str) -> JsonValue:
        response = self._client.get(path)
        _raise_for_status(response)
        return cast(JsonValue, response.json())

    def _post(self, path: str, request: dict[str, object]) -> JsonValue:
        response = self._client.post(path, json=request)
        _raise_for_status(response)
        return cast(JsonValue, response.json())


def _raise_for_status(response: httpx.Response) -> None:
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        status = f"HTTP {response.status_code} {response.reason_phrase}"
        try:
            payload = response.json()
        except ValueError:
            response_text = response.text.strip()
            raise TrainingApiError(f"{status}: {response_text}" if response_text else status) from error

        if isinstance(payload, dict):
            code = payload.get("code")
            response_detail = payload.get("detail")
            prefix = code if isinstance(code, str) else status
            if isinstance(response_detail, str):
                raise TrainingApiError(f"{prefix}: {response_detail}") from error
            if isinstance(response_detail, list):
                messages = [
                    f"{'.'.join(str(part) for part in item.get('loc', []))}: {item.get('msg', 'invalid value')}"
                    for item in response_detail
                    if isinstance(item, dict)
                ]
                if messages:
                    raise TrainingApiError(f"{prefix}: {'; '.join(messages)}") from error
        raise TrainingApiError(f"{status}: {response.text.strip()}") from error

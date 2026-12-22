from __future__ import annotations

from typing import Any, cast

import httpx

from training.application.artifact_report import InferenceHoldings, InferenceUnavailable


class HttpInferenceCheckpoints:
    """Asks the station's inference service which published outputs it has staged and loaded"""

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def holdings(self) -> InferenceHoldings:
        try:
            policies = self._get("/inference/policies")["policies"]
            # relative_ref -> manifest digest, per policy type, for staged published outputs only
            published = {
                policy["type"]: {
                    entry["relative_ref"]: entry["provenance"]["manifest_digest"]
                    for entry in self._get("/inference/checkpoints/available", type=policy["type"])["checkpoints"]
                    if entry["staged"] and entry.get("provenance")
                }
                for policy in policies
            }
            status = self._get("/inference/status")
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            raise InferenceUnavailable(f"inference at {self._client.base_url}: {error}") from error
        staged = frozenset(digest for outputs in published.values() for digest in outputs.values())
        return InferenceHoldings(staged=staged, loaded=_loaded(published.get(status.get("policy_type"), {}), status))

    def _get(self, path: str, **params: str) -> dict[str, Any]:
        response = self._client.get(path, params=params)
        response.raise_for_status()
        return cast(dict[str, Any], response.json())


def _loaded(outputs: dict[str, str], status: dict[str, Any]) -> str | None:
    # inference loads a path inside a published output too, and checks the output's manifest for it
    checkpoint = status.get("checkpoint")
    if not checkpoint:
        return None
    for relative_ref, digest in outputs.items():
        if checkpoint == relative_ref or checkpoint.startswith(f"{relative_ref}/"):
            return digest
    return None

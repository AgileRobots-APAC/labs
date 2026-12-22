from __future__ import annotations

import json
import os
import re
from pathlib import Path

from pipeline_artifacts.manifest import STAGE_COMPLETE_MARKER

_PROVENANCE = ".artifact-source.json"
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


def hub_model_is_staged(destination: str | Path, repo_id: str, revision: str) -> bool:
    target = Path(destination)
    provenance = target / _PROVENANCE
    if not (target / STAGE_COMPLETE_MARKER).is_file() or not provenance.is_file():
        return False
    try:
        source = json.loads(provenance.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    if not isinstance(source, dict):
        return False
    stored_repo = source.get("repo_id")
    stored_revision = source.get("revision")
    return (
        isinstance(stored_repo, str)
        and isinstance(stored_revision, str)
        and (stored_repo == repo_id and stored_revision == revision)
    )


def stage_hub_model(repo_id: str, revision: str, destination: str | Path) -> Path:
    if _COMMIT_SHA.fullmatch(revision) is None:
        raise ValueError("Hub model revision must be a 40-character commit SHA")

    target = Path(destination)
    if hub_model_is_staged(target, repo_id, revision):
        return target
    if (target / STAGE_COMPLETE_MARKER).exists():
        raise ValueError(f"staged model at {target} does not match {repo_id}@{revision}")

    target.mkdir(parents=True, exist_ok=True)
    _snapshot_download(repo_id, target, revision=revision)
    if not any(path.name not in {_PROVENANCE, STAGE_COMPLETE_MARKER} for path in target.iterdir()):
        raise FileNotFoundError(f"download of {repo_id}@{revision} produced no model files under {target}")

    provenance = target / _PROVENANCE
    temporary = provenance.with_suffix(".tmp")
    temporary.write_text(json.dumps({"repo_id": repo_id, "revision": revision}, sort_keys=True) + "\n")
    os.replace(temporary, provenance)
    _mark_complete(target)
    return target


def _snapshot_download(
    repo_id: str,
    local_dir: Path,
    *,
    revision: str | None = None,
    allow_patterns: list[str] | None = None,
) -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    token = os.environ.get("HF_TOKEN") or None
    try:
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=allow_patterns,
            local_dir=str(local_dir),
            token=token,
        )
    except (GatedRepoError, HfHubHTTPError) as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if isinstance(error, GatedRepoError) or status in (401, 403):
            reason = "no HF_TOKEN is set" if token is None else "the HF_TOKEN lacks access"
            raise PermissionError(
                f"HF denied download of gated repo {repo_id!r}: {reason}. Set HF_TOKEN in the deployment env and "
                "accept the repo's license on the Hub for that account."
            ) from error
        raise


def _mark_complete(target: Path) -> None:
    marker = target / STAGE_COMPLETE_MARKER
    temporary = marker.with_suffix(".tmp")
    temporary.write_text("ok\n")
    os.replace(temporary, marker)

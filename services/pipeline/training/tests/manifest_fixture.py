from __future__ import annotations

import hashlib
from pathlib import Path

from pipeline_artifacts.manifest import (
    MANIFEST_FILENAME,
    STAGE_COMPLETE_MARKER,
    DatasetManifest,
    content_digest,
    serialize_manifest,
)
from pipeline_configs import PolicyContract

DEPLOYMENT_CONTRACT = Path(__file__).parents[4] / "deployments/fr3_duo_example/config_contract_gr00t.yml"
CONTRACT = PolicyContract.from_yaml(DEPLOYMENT_CONTRACT)
CONTRACT_CONTENT: dict[str, object] = CONTRACT.model_dump(mode="json")
PAYLOAD = {
    "meta/info.json": b"{}",
    "data/chunk-000/file-000.parquet": b"rows",
    "videos/observation.images.head/chunk-000/file-000.mp4": b"frames",
}


def dataset_manifest(files: dict[str, bytes] = PAYLOAD) -> DatasetManifest:
    return DatasetManifest.model_validate(
        {
            "manifest_version": 1,
            "producer": {"service": "dataset-builder", "version": "abc"},
            "files": [
                {"path": path, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
                for path, content in files.items()
            ],
            "dataset": {
                "format": "lerobot",
                "codebase_version": "v3.0",
                "fps": 30,
                "episodes": [{"index": 0, "task": "pick", "length": 10}],
                "source_episode_ids": ["ep-0"],
                "policy_contract": {
                    "policy_type": "gr00t",
                    "content": CONTRACT_CONTENT,
                    "digest": content_digest(CONTRACT_CONTENT),
                },
            },
        }
    )


def write_manifested_dataset(root: Path, files: dict[str, bytes] = PAYLOAD) -> DatasetManifest:
    """Writes `files` and a manifest of PAYLOAD, so passing other files produces a dataset that drifted"""
    for path, content in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(content)
    manifest = dataset_manifest()
    (root / MANIFEST_FILENAME).write_bytes(serialize_manifest(manifest))
    (root / STAGE_COMPLETE_MARKER).write_bytes(b"")
    return manifest

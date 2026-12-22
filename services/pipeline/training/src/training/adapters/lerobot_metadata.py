from __future__ import annotations

from pipeline_artifacts.dataset_reader import INFO, DatasetStructureError, read_json
from pipeline_artifacts.manifest import MANIFEST_FILENAME, DatasetManifest, manifest_digest, parse_manifest
from pydantic import ValidationError

from training.application.catalog import DatasetEntry


def dataset_entry(
    uri: str, backends: tuple[str, ...], info_content: bytes | None, manifest_content: bytes | None
) -> DatasetEntry:
    """Reads only meta/info.json and the manifest, so listing many datasets stays two small reads each"""
    try:
        info = read_json(info_content, INFO)
    except DatasetStructureError as error:
        return DatasetEntry(uri=uri, backends=backends, problem=str(error))
    if info is None:
        return DatasetEntry(uri=uri, backends=backends, problem=f"{INFO}: missing")
    version, episodes = info.get("codebase_version"), info.get("total_episodes")
    entry = DatasetEntry(
        uri=uri,
        backends=backends,
        codebase_version=version if isinstance(version, str) else None,
        episodes=episodes if isinstance(episodes, int) else None,
    )
    if manifest_content is None:
        return entry
    try:
        manifest = parse_manifest(manifest_content)
    except ValidationError as error:
        return entry.model_copy(update={"problem": f"{MANIFEST_FILENAME}: invalid: {error}"})
    if not isinstance(manifest, DatasetManifest):
        return entry.model_copy(update={"problem": f"{MANIFEST_FILENAME}: describes a {manifest.kind}"})
    return entry.model_copy(
        update={"manifest_digest": manifest_digest(manifest), "producer": manifest.producer.service}
    )

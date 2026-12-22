from __future__ import annotations

from collections.abc import Mapping

from pipeline_artifacts.manifest import CheckpointManifest, ManifestFile
from pipeline_artifacts.refs import parse_ref

from training.application.ports import ArtifactStore, PublicationProgress
from training.domain.models import JobSpec, ProducedCheckpoint, PublishedCheckpointRef


class RoutedArtifactStore:
    def __init__(self, run_store: ArtifactStore, publishers: Mapping[str, ArtifactStore]) -> None:
        self._run_store = run_store
        self._publishers = publishers

    def committed_checkpoints(self, spec: JobSpec) -> list[ProducedCheckpoint]:
        return self._run_store.committed_checkpoints(spec)

    def run_complete(self, spec: JobSpec) -> bool:
        return self._run_store.run_complete(spec)

    def progress_lines(self, spec: JobSpec) -> list[str]:
        return self._run_store.progress_lines(spec)

    def failure_reason(self, spec: JobSpec) -> str | None:
        return self._run_store.failure_reason(spec)

    def checkpoint_files(self, spec: JobSpec, produced: ProducedCheckpoint) -> tuple[ManifestFile, ...]:
        return self._run_store.checkpoint_files(spec, produced)

    def output_taken(self, spec: JobSpec) -> bool:
        return self._publisher(spec).output_taken(spec)

    def publish_checkpoint(
        self,
        spec: JobSpec,
        produced: ProducedCheckpoint,
        manifest: CheckpointManifest,
        progress: PublicationProgress,
    ) -> PublishedCheckpointRef:
        return self._publisher(spec).publish_checkpoint(spec, produced, manifest, progress)

    def _publisher(self, spec: JobSpec) -> ArtifactStore:
        scheme = parse_ref(spec.output.uri).scheme
        try:
            return self._publishers[scheme]
        except KeyError:
            raise ValueError(f"no artifact publisher configured for output scheme {scheme!r}") from None

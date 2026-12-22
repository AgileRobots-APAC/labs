from training.adapters.artifact_routing import RoutedArtifactStore
from training.domain.models import CheckpointRef, ProducedCheckpoint


class FakeStore:
    def __init__(self, name: str) -> None:
        self.name = name
        self.published: list[tuple[str, object]] = []

    def committed_checkpoints(self, spec):
        return [ProducedCheckpoint(step=10, path="/local/checkpoint")]

    def run_complete(self, spec):
        return True

    def checkpoint_files(self, spec, produced):
        return (self.name,)

    def output_taken(self, spec):
        return self.name == "s3"

    def publish_checkpoint(self, spec, produced, manifest, progress):
        self.published.append((produced.path, manifest, progress))
        return CheckpointRef(uri=f"{self.name}:published")


def test_artifact_router_uses_run_store_for_discovery_and_output_scheme_for_publication() -> None:
    local = FakeStore("local")
    s3 = FakeStore("s3")
    router = RoutedArtifactStore(local, {"local": local, "s3": s3})
    spec = type("Spec", (), {"output": CheckpointRef(uri="s3:bucket/output")})()

    [checkpoint] = router.committed_checkpoints(spec)
    progress, manifest = object(), object()
    published = router.publish_checkpoint(spec, checkpoint, manifest, progress)

    assert router.run_complete(spec) is True
    assert router.checkpoint_files(spec, checkpoint) == ("local",)
    assert local.published == []
    assert s3.published == [("/local/checkpoint", manifest, progress)]
    assert published.uri == "s3:published"


def test_artifact_router_checks_an_output_in_the_publisher_of_its_scheme() -> None:
    router = RoutedArtifactStore(FakeStore("local"), {"local": FakeStore("local"), "s3": FakeStore("s3")})

    def spec(uri: str) -> object:
        return type("Spec", (), {"output": CheckpointRef(uri=uri)})()

    assert router.output_taken(spec("s3:bucket/output")) is True
    assert router.output_taken(spec("local:output")) is False

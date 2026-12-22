from pathlib import Path, PurePosixPath

from pipeline_artifacts.manifest import PUBLICATION_COMPLETE_MARKER, STAGE_COMPLETE_MARKER


def parse_local_uri(uri: str) -> PurePosixPath:
    scheme, separator, value = uri.partition(":")
    path = PurePosixPath(value)
    if scheme != "local" or not separator or not value or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"invalid local URI: {uri!r}")
    return path


def is_loadable_checkpoint(path: Path) -> bool:
    return (path / STAGE_COMPLETE_MARKER).is_file() or (path / PUBLICATION_COMPLETE_MARKER).is_file()

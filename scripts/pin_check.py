"""Fail when pipeline services pin a shared model library at different versions."""

import sys
import tomllib
from pathlib import Path

PIPELINE = Path(__file__).parents[1] / "services" / "pipeline"
# a dataset must be written, and a policy trained, by the library version that serves it; the trainer image
# syncs the sidecar lock's trainer group, so lerobot/uv.lock pins both
SHARED_PINS = {
    "lerobot": ("dataset-builder/uv.lock", "lerobot/uv.lock"),
}


def pinned_versions(path: Path, package: str) -> set[str]:
    if path.name != "uv.lock":
        raise ValueError(
            f"{path} is not a uv.lock: only a lock proves what an image installs"
        )
    return {
        entry["version"]
        for entry in tomllib.loads(path.read_text())["package"]
        if entry["name"] == package
    }


def is_single_pin(pins: dict[str, set[str]]) -> bool:
    # a source missing the package counts as drift, since no single pin exists
    return len(set().union(*pins.values())) == 1 and all(pins.values())


def main() -> int:
    drifted = []
    for package, sources in SHARED_PINS.items():
        pins = {
            source: pinned_versions(PIPELINE / source, package) for source in sources
        }
        if is_single_pin(pins):
            print(f"{package}=={next(iter(pins[sources[0]]))} in {', '.join(sources)}")
        else:
            drifted.append(f"{package}: {pins}")
    if drifted:
        print("Pinned versions drifted:\n  " + "\n  ".join(drifted), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

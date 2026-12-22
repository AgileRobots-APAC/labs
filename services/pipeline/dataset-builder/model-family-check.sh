#!/bin/bash
# Fails the image build when a family's install is broken or carries what its image must not, e.g. after a vendor bump

set -euo pipefail

case "${1:-}" in
    lerobot)
        converter=lerobot_conversion.lerobot_converter
        # distribution names, since GUI opencv-python and the headless wheel both provide cv2
        forbidden=(opencv-python)
        ;;
    *)
        echo "Unknown model family '${1:-}', expected lerobot" >&2
        exit 1
        ;;
esac

uv run --no-sync python - "${converter}" "${forbidden[@]}" <<'EOF'
import importlib
import sys
from importlib import metadata

converter, *forbidden = sys.argv[1:]
# main imports it only once a build runs, so its imports are checked here
importlib.import_module(converter)
# the CLI must import with only this family installed
importlib.import_module("main")

installed = []
for name in forbidden:
    try:
        installed.append(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        pass
if installed:
    sys.exit(f"Must not be installed: {', '.join(installed)}")

try:
    import torch
except ImportError:
    pass
else:
    # CUDA torch imports fine without a GPU, so only its build shows the CPU index was bypassed
    if torch.version.cuda is not None:
        sys.exit(f"torch {torch.__version__} is a CUDA build, expected the CPU wheel")
EOF

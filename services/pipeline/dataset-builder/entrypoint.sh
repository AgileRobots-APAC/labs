#!/bin/bash

set -eo pipefail

source /opt/ros/jazzy/setup.bash
echo "source /opt/ros/jazzy/setup.bash" >>~/.bashrc

if [ "${1:-}" = "import" ]; then
    shift
    uv run --no-sync src/import_dataset.py "$@"
else
    uv run --no-sync src/main.py "$@"
fi

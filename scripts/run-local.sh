#!/usr/bin/env bash
# Run the pipeline on a ROS 2 host, without starting hardware drivers.
set -eo pipefail
export PATH="$HOME/.local/bin:$PATH"

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
STATION_DIR=${STATION_DIR:-$REPO_ROOT/deployments/fr3_duo_example}
RUN_DIR=${RUN_DIR:-$REPO_ROOT/.local-run}
DATA_ROOT=${DATA_ROOT:-$REPO_ROOT/data}
ROS_SETUP=${ROS_SETUP:-/opt/ros/jazzy/setup.bash}
UV_BIN=${UV_BIN:-$(command -v uv || echo "$HOME/.local/bin/uv")}

source "$ROS_SETUP"
for tool in node npm ffmpeg ffprobe; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "Missing dependency: $tool" >&2
        exit 1
    fi
done
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-100}
export LOG_LEVEL=${LOG_LEVEL:-INFO}

for service in data-collection data-recorder data-processor; do
    service_dir="$REPO_ROOT/services/pipeline/$service"
    if [[ ! -x "$service_dir/.venv/bin/python" ]]; then
        (cd "$service_dir" && "$UV_BIN" sync --frozen)
    fi
done

mkdir -p "$RUN_DIR" "$DATA_ROOT"
RUN_DIR=$(cd "$RUN_DIR" && pwd)
DATA_ROOT=$(cd "$DATA_ROOT" && pwd)
export RUN_DIR DATA_ROOT STATION_DIR

"$REPO_ROOT/services/pipeline/data-collection/.venv/bin/python" - <<'PY'
import os
from pathlib import Path
import shutil

import yaml

station = Path(os.environ["STATION_DIR"])
run = Path(os.environ["RUN_DIR"])
data_root = Path(os.environ["DATA_ROOT"])
if station.resolve() == run.resolve():
    raise ValueError("RUN_DIR must differ from STATION_DIR")
for name in ("config_station.yml", "config_tasks.yml"):
    shutil.copyfile(station / name, run / name)
for name in ("config_data_collection.yml", "config_data_recorder.yml", "config_data_processor.yml"):
    config = yaml.safe_load((station / name).read_text()) or {}
    if name == "config_data_recorder.yml":
        config["output_path"] = str(data_root / "raw_episodes")
    else:
        section = "data_collection" if name == "config_data_collection.yml" else "data_processor"
        config[section]["raw_data_path"] = str(data_root / "raw_episodes")
        config[section]["processed_data_path"] = str(data_root / "processed_episodes")
    (run / name).write_text(yaml.safe_dump(config))
PY

UI_DIR="$REPO_ROOT/services/pipeline/data-collection-ui"
if [[ ! -d "$UI_DIR/node_modules" ]]; then
    (cd "$UI_DIR" && npm ci)
fi
(cd "$UI_DIR" && npm run build)

pids=()
cleanup() {
    trap - EXIT INT TERM
    if [[ ${#pids[@]} -gt 0 ]]; then
        kill -TERM "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
    rm -f "$RUN_DIR/runner.pid"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cd "$RUN_DIR"
echo "$$" >"$RUN_DIR/runner.pid"
export DATA_COLLECTION_CONFIG_FILE="$RUN_DIR/config_data_collection.yml"
export DATA_RECORDER_CONFIG_FILE="$RUN_DIR/config_data_recorder.yml"
export STATION_CONFIG_FILE="$RUN_DIR/config_station.yml"

for service in data-collection data-recorder data-processor; do
    service_dir="$REPO_ROOT/services/pipeline/$service"
    PYTHONPATH="$service_dir/src${PYTHONPATH:+:$PYTHONPATH}" \
        "$service_dir/.venv/bin/python" "$service_dir/src/main.py" >"$RUN_DIR/$service.log" 2>&1 &
    pids+=("$!")
done
(cd "$UI_DIR" && exec node server.js) >"$RUN_DIR/data-collection-ui.log" 2>&1 &
pids+=("$!")

echo "LABS pipeline starting; logs: $RUN_DIR"
echo "UI: http://localhost:${PORT:-4000}/collect"
echo "Press Ctrl+C to stop all pipeline services."
wait -n "${pids[@]}"

#!/usr/bin/env bash
# Normalised host roots as `export` lines, resolved as compose does (shell, .env, default), which Task's env does not

set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

from_dotenv() {
    [[ -f .env ]] || return 0
    sed -n "s/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}$1=//p" .env | tail -n 1 |
        sed -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/"
}

setting() {
    local value="${!1:-}"
    printf '%s' "${value:-$(from_dotenv "$1")}"
}

root() {
    local value
    value="$(setting "$1")"
    realpath -m -- "${value:-$2}"
}

data_root="$(root DATA_ROOT ../../data)"
printf 'export DATA_ROOT=%q\n' "$data_root"
printf 'export CHECKPOINTS_DIR=%q\n' "$(root CHECKPOINTS_DIR ../../data/checkpoints)"
printf 'export TRAINING_DATASETS_ROOT=%q\n' "$(root TRAINING_DATASETS_ROOT "$data_root/datasets/lerobot")"

# extends .env's COMPOSE_FILE (optional services, deployments/README.md) rather than replacing it
compose_file="$(setting COMPOSE_FILE)"
compose_file="${compose_file:-docker-compose.yml}"
for override in TRAINING_SERVICE_PROFILE:training INFERENCE_AWS_PROFILE:inference; do
    name="${override%%:*}"
    profile="$(setting "$name")"
    if [[ -n "$profile" ]]; then
        printf 'export %s=%q\n' "$name" "$profile"
        file="docker-compose.${override#*:}-aws.yml"
        [[ ":$compose_file:" == *":$file:"* ]] || compose_file+=":$file"
    fi
done
# unset otherwise, so compose still picks up a local docker-compose.override.yml
[[ "$compose_file" == docker-compose.yml ]] || printf 'export COMPOSE_FILE=%q\n' "$compose_file"

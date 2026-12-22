#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_DIR="$(dirname -- "$SCRIPT_DIR")"
[[ -f "$SERVICE_DIR/.env" ]] || {
    echo "copy .env.example to .env and fill it in" >&2
    exit 1
}
source "$SCRIPT_DIR/source-env.sh"
source_env_keeping_exports "$SERVICE_DIR/.env"

# Rendered policies hold the account's ARNs, so they stay in the gitignored iam/rendered/
uv run --project "$SERVICE_DIR" --frozen --quiet python -m training.aws_setup \
    --iam-dir "$SERVICE_DIR/iam" --out-dir "$SERVICE_DIR/iam/rendered"

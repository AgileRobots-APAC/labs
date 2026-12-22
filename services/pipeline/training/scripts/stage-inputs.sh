#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_DIR="$(dirname -- "$SCRIPT_DIR")"
source "$SCRIPT_DIR/source-env.sh"
[[ -f "$SERVICE_DIR/.env" ]] && source_env_keeping_exports "$SERVICE_DIR/.env"

: "${DATASET_BUCKET:?Set DATASET_BUCKET (copy .env.example to .env)}"
: "${CHECKPOINT_BUCKET:?Set CHECKPOINT_BUCKET (copy .env.example to .env)}"
: "${DATASET_VERSION:?Set DATASET_VERSION}"
: "${BASE_MODEL_VERSION:?Set BASE_MODEL_VERSION}"
: "${DATASET_DIR:?Set DATASET_DIR}"
: "${BASE_MODEL_DIR:?Set BASE_MODEL_DIR}"

# Same placeholder names as iam/*-policy.json; base model defaults into the checkpoint bucket.
DATASET_PREFIX="${DATASET_PREFIX:-datasets}"
BASE_MODEL_BUCKET="${BASE_MODEL_BUCKET:-$CHECKPOINT_BUCKET}"
BASE_MODEL_PREFIX="${BASE_MODEL_PREFIX:-base-models}"

INPUTS_ENV_FILE="${INPUTS_ENV_FILE:-.training-inputs.env}"
DATASET_REF="s3:${DATASET_BUCKET}/${DATASET_PREFIX}/${DATASET_VERSION}"
BASE_MODEL_REF="s3:${BASE_MODEL_BUCKET}/${BASE_MODEL_PREFIX}/${BASE_MODEL_VERSION}"

# Uploads with each file's manifest SHA-256 as its S3 checksum and writes .stage_complete last
PINNED_DATASET_REF="$(uv run --project "$SERVICE_DIR" --frozen --quiet python -m pipeline_artifacts.s3_staging "$DATASET_DIR" "$DATASET_REF")"
DATASET_MANIFEST_DIGEST="${PINNED_DATASET_REF##*@}"

# aws s3 sync stats every file (incl. excluded ones) while walking the tree, so root-owned,
# unreadable .cache/huggingface/* bookkeeping there still fails the sync even with --exclude.
# Copy everything else into a scratch dir and sync from there instead. BASE_MODEL_DIR's
# ancestors can be root-owned (no write access), so walk up to the nearest writable ancestor.
# --reflink=auto: CoW clone if the filesystem supports it, else a plain copy — files under
# BASE_MODEL_DIR are commonly root-owned (mounted-in downloads), and cp -al's hardlinks are
# blocked by protected_hardlinks (EPERM) for files the caller doesn't own; copying only needs
# read access.
base_model_stage_root="$BASE_MODEL_DIR"
while [[ ! -w "$(dirname "$base_model_stage_root")" ]]; do
    base_model_stage_root="$(dirname "$base_model_stage_root")"
done
BASE_MODEL_STAGE_DIR="$(mktemp -d "$(dirname "$base_model_stage_root")/.stage-XXXXXX")"
trap 'rm -rf "$BASE_MODEL_STAGE_DIR"' EXIT
find "$BASE_MODEL_DIR" -mindepth 1 -maxdepth 1 ! -name '.cache' -exec cp -a --reflink=auto {} "$BASE_MODEL_STAGE_DIR/" \;
aws s3 sync "$BASE_MODEL_STAGE_DIR/" "s3://${BASE_MODEL_BUCKET}/${BASE_MODEL_PREFIX}/${BASE_MODEL_VERSION}/" --no-follow-symlinks
aws s3api put-object --bucket "$BASE_MODEL_BUCKET" --key "${BASE_MODEL_PREFIX}/${BASE_MODEL_VERSION}/.stage_complete" >/dev/null

umask 077
{
    printf 'export DATASET_BUCKET=%q\n' "$DATASET_BUCKET"
    printf 'export DATASET_PREFIX=%q\n' "$DATASET_PREFIX"
    printf 'export CHECKPOINT_BUCKET=%q\n' "$CHECKPOINT_BUCKET"
    printf 'export BASE_MODEL_BUCKET=%q\n' "$BASE_MODEL_BUCKET"
    printf 'export BASE_MODEL_PREFIX=%q\n' "$BASE_MODEL_PREFIX"
    printf 'export DATASET_VERSION=%q\n' "$DATASET_VERSION"
    printf 'export DATASET_REF=%q\n' "$DATASET_REF"
    printf 'export DATASET_MANIFEST_DIGEST=%q\n' "$DATASET_MANIFEST_DIGEST"
    printf 'export BASE_MODEL_REF=%q\n' "$BASE_MODEL_REF"
} >"$INPUTS_ENV_FILE"

printf 'Wrote training input environment to %s\n' "$INPUTS_ENV_FILE"
printf 'Dataset root: set training.backends.aws_batch.storage.datasets in deployments/<deployment>/config_training.yml to %s\n' "s3:${DATASET_BUCKET}/${DATASET_PREFIX}"
printf 'Base model: set training.backends.aws_batch.base_models.<recipe> in deployments/<deployment>/config_training.yml to %s\n' "$BASE_MODEL_REF"

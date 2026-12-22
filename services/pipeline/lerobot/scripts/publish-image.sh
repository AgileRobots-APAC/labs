#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_DIR="$(dirname -- "$SCRIPT_DIR")"
[[ -f "$SERVICE_DIR/.env" ]] && source "$SERVICE_DIR/.env"

: "${AWS_ACCOUNT_ID:?Set AWS_ACCOUNT_ID (copy .env.example to .env)}"
AWS_REGION="${AWS_REGION:-eu-central-1}"
ECR_REPOSITORY="${LEROBOT_ECR_REPOSITORY:-labs/lerobot}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
ECR_REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
ECR_URI="${ECR_REGISTRY}/${ECR_REPOSITORY}"

aws ecr describe-repositories --region "$AWS_REGION" --repository-names "$ECR_REPOSITORY" >/dev/null 2>&1 ||
    aws ecr create-repository --region "$AWS_REGION" --repository-name "$ECR_REPOSITORY" >/dev/null

aws ecr get-login-password --region "$AWS_REGION" |
    docker login --username AWS --password-stdin "$ECR_REGISTRY"

docker build \
    --file "$SERVICE_DIR/lerobot.dockerfile" \
    --target prod \
    --build-context "packages=$SERVICE_DIR/../packages" \
    --build-arg "BUILD_CREATED=$(date -u +'%Y-%m-%dT%H:%M:%SZ')" \
    --build-arg "BUILD_TARGET=prod" \
    --build-arg "BUILD_VERSION=$(git -C "$SERVICE_DIR" rev-parse HEAD 2>/dev/null || printf latest)" \
    --build-arg "GIT_COMMIT=$(git -C "$SERVICE_DIR" rev-parse HEAD 2>/dev/null || printf latest)" \
    --tag "${ECR_URI}:${IMAGE_TAG}" \
    "$SERVICE_DIR"

docker push "${ECR_URI}:${IMAGE_TAG}"

IMAGE_DIGEST="$(aws ecr describe-images --region "$AWS_REGION" \
    --repository-name "$ECR_REPOSITORY" --image-ids "imageTag=$IMAGE_TAG" \
    --query 'imageDetails[0].imageDigest' --output text)"

LEROBOT_BASE_IMAGE="${ECR_URI}@${IMAGE_DIGEST}"
printf '\nexport LEROBOT_BASE_IMAGE=%q\n' "$LEROBOT_BASE_IMAGE"

# keep the training .env pinned to the digest just pushed, without disturbing its other values
TRAINING_ENV_FILE="$SERVICE_DIR/../training/.env"
touch "$TRAINING_ENV_FILE"
TRAINING_ENV_TMP="$(mktemp "$TRAINING_ENV_FILE.XXXXXX")"
grep -v '^export LEROBOT_BASE_IMAGE=' "$TRAINING_ENV_FILE" >"$TRAINING_ENV_TMP" || true
printf 'export LEROBOT_BASE_IMAGE=%q\n' "$LEROBOT_BASE_IMAGE" >>"$TRAINING_ENV_TMP"
mv "$TRAINING_ENV_TMP" "$TRAINING_ENV_FILE"

printf 'Updated %s with LEROBOT_BASE_IMAGE\n' "$TRAINING_ENV_FILE"

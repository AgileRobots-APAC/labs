#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_DIR="$(dirname -- "$SCRIPT_DIR")"
source "$SCRIPT_DIR/source-env.sh"
[[ -f "$SERVICE_DIR/.env" ]] && source_env_keeping_exports "$SERVICE_DIR/.env"

: "${AWS_ACCOUNT_ID:?Set AWS_ACCOUNT_ID (copy .env.example to .env)}"
: "${LEROBOT_BASE_IMAGE:?Run the LeRobot image publisher and export its LEROBOT_BASE_IMAGE output}"
AWS_REGION="${AWS_REGION:-eu-central-1}"
ECR_REPOSITORY="${TRAINING_ECR_REPOSITORY:-labs/lerobot-training}"
IMAGE_TAG="${IMAGE_TAG:-$(git -C "$SERVICE_DIR" describe --always --dirty --exclude '*' 2>/dev/null || true)}"
: "${IMAGE_TAG:?Set IMAGE_TAG: no git checkout to take the commit from}"
ECR_REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
ECR_URI="${ECR_REGISTRY}/${ECR_REPOSITORY}"

aws ecr describe-repositories --region "$AWS_REGION" --repository-names "$ECR_REPOSITORY" >/dev/null 2>&1 ||
    aws ecr create-repository --region "$AWS_REGION" --repository-name "$ECR_REPOSITORY" >/dev/null

aws ecr get-login-password --region "$AWS_REGION" |
    docker login --username AWS --password-stdin "$ECR_REGISTRY"

docker build --file "$SERVICE_DIR/lerobot-training.dockerfile" \
    --build-context "packages=$SERVICE_DIR/../packages" \
    --build-arg "LEROBOT_BASE_IMAGE=${LEROBOT_BASE_IMAGE}" \
    --tag "${ECR_URI}:${IMAGE_TAG}" "$SERVICE_DIR"
docker push "${ECR_URI}:${IMAGE_TAG}"

IMAGE_DIGEST="$(aws ecr describe-images --region "$AWS_REGION" \
    --repository-name "$ECR_REPOSITORY" --image-ids "imageTag=$IMAGE_TAG" \
    --query 'imageDetails[0].imageDigest' --output text)"

IMAGE_ENV_FILE="${IMAGE_ENV_FILE:-.training-image.env}"
umask 077
printf 'export TRAINING_IMAGE=%q\n' "${ECR_URI}@${IMAGE_DIGEST}" >"$IMAGE_ENV_FILE"

printf 'Wrote training image environment to %s\n' "$IMAGE_ENV_FILE"
printf 'Set training.backends.aws_batch.image in deployments/<deployment>/config_training.yml to %s\n' "${ECR_URI}@${IMAGE_DIGEST}"

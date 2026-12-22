#!/usr/bin/env bash

set -euo pipefail

JOB_ID="${1:?usage: scripts/inspect-job.sh <job-id>}"
: "${CHECKPOINT_BUCKET:?Source .training-inputs.env}"

AWS_REGION="${AWS_REGION:-eu-central-1}"
TRAINING_URL="${TRAINING_URL:-http://127.0.0.1:3003}"
: "${TRAINING_OPERATOR_TOKEN_FILE:?set to deployments/<station>/.secrets/training-operator-token}"
TRAINING_OPERATOR_TOKEN="$(<"$TRAINING_OPERATOR_TOKEN_FILE")"
PRIVATE_BUCKET="${TRAINING_S3_PRIVATE_BUCKET:-$CHECKPOINT_BUCKET}"
PRIVATE_RUNS_PREFIX="${TRAINING_S3_PRIVATE_RUNS_PREFIX:-.training/runs}"

RECORD="$(curl -fsS -H "Authorization: Bearer ${TRAINING_OPERATOR_TOKEN}" "${TRAINING_URL}/training/jobs/${JOB_ID}")"
jq . <<<"$RECORD"
OUTPUT_REF="$(jq -er '.spec.output.uri' <<<"$RECORD")"
OUTPUT_LOCATION="${OUTPUT_REF#s3:}"
OUTPUT_BUCKET="${OUTPUT_LOCATION%%/*}"
OUTPUT_PREFIX="${OUTPUT_LOCATION#*/}"

if [[ "$OUTPUT_REF" != s3:*/* || -z "$OUTPUT_BUCKET" || -z "$OUTPUT_PREFIX" ]]; then
    printf 'Job %s has no s3: output: %s\n' "$JOB_ID" "$OUTPUT_REF" >&2
    exit 1
fi

curl -fsS -H "Authorization: Bearer ${TRAINING_OPERATOR_TOKEN}" \
    "${TRAINING_URL}/training/jobs/${JOB_ID}/logs" | jq -r '.lines[]'
aws batch describe-jobs --region "$AWS_REGION" --jobs "$(jq -er '.handle' <<<"$RECORD")" \
    --query 'jobs[0].{status:status,reason:statusReason,stream:container.logStreamName}'

aws s3 ls "s3://${PRIVATE_BUCKET}/${PRIVATE_RUNS_PREFIX}/${JOB_ID}/" --recursive
aws s3 ls "s3://${OUTPUT_BUCKET}/${OUTPUT_PREFIX}/" --recursive
aws s3api head-object --bucket "$OUTPUT_BUCKET" \
    --key "${OUTPUT_PREFIX}/.publication_complete"

if [[ "${RETRY_PUBLICATION:-0}" == "1" ]]; then
    curl -fsS -X POST -H "Authorization: Bearer ${TRAINING_OPERATOR_TOKEN}" \
        "${TRAINING_URL}/training/jobs/${JOB_ID}/publish" | jq .
fi

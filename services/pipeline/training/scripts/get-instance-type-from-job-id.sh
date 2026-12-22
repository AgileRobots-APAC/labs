#!/usr/bin/env bash

set -euo pipefail

JOB_ID="${1:?usage: scripts/get-instance-type-from-job-id.sh <job-id>}"
AWS_REGION="${AWS_REGION:-eu-central-1}"

JOB="$(aws batch describe-jobs --region "$AWS_REGION" --jobs "$JOB_ID")"
[[ "$(jq '.jobs | length' <<<"$JOB")" -gt 0 ]] || {
    echo "No such Batch job: $JOB_ID" >&2
    exit 1
}

TASK_ARN="$(jq -r '.jobs[0].ecsProperties.taskProperties[0].taskArn // .jobs[0].container.taskArn // empty' <<<"$JOB")"
JOB_QUEUE_ARN="$(jq -r '.jobs[0].jobQueue' <<<"$JOB")"
JOB_STARTED_MS="$(jq -r '.jobs[0].startedAt // .jobs[0].createdAt' <<<"$JOB")"
JOB_STOPPED_MS="$(jq -r '.jobs[0].stoppedAt // empty' <<<"$JOB")"
[[ -n "$JOB_STOPPED_MS" ]] || JOB_STOPPED_MS="$(($(date +%s) * 1000))"
JOB_START_EPOCH="$((JOB_STARTED_MS / 1000))"
JOB_STOP_EPOCH="$((JOB_STOPPED_MS / 1000))"

# Cluster/ASG aren't fixed: derive from the job's own queue so this works for any queue, not just training's.
COMPUTE_ENV_ARN="$(aws batch describe-job-queues --region "$AWS_REGION" --job-queues "$JOB_QUEUE_ARN" \
    --query 'jobQueues[0].computeEnvironmentOrder[0].computeEnvironment' --output text)"
read -r CE_NAME CLUSTER_ARN <<<"$(aws batch describe-compute-environments --region "$AWS_REGION" \
    --compute-environments "$COMPUTE_ENV_ARN" \
    --query 'computeEnvironments[0].[computeEnvironmentName,ecsClusterArn]' --output text)"
CLUSTER="${CLUSTER_ARN##*/}"

INSTANCE_ID=""

if [[ -n "$TASK_ARN" ]]; then
    CONTAINER_INSTANCE_ARN="$(aws ecs describe-tasks --region "$AWS_REGION" --cluster "$CLUSTER" --tasks "$TASK_ARN" \
        --query 'tasks[0].containerInstanceArn' --output text 2>/dev/null || true)"
    if [[ -n "$CONTAINER_INSTANCE_ARN" && "$CONTAINER_INSTANCE_ARN" != "None" ]]; then
        INSTANCE_ID="$(aws ecs describe-container-instances --region "$AWS_REGION" --cluster "$CLUSTER" \
            --container-instances "$CONTAINER_INSTANCE_ARN" --query 'containerInstances[0].ec2InstanceId' --output text)"
    fi
fi

if [[ -z "$INSTANCE_ID" ]]; then
    # ECS purges stopped-task state within roughly an hour, so old jobs need the instance found by
    # time-correlating the job's run window against the compute environment's ASG scaling history.
    echo "ECS task data for $JOB_ID has expired; falling back to ASG scaling-activity correlation" >&2

    ASG_NAME="$(aws autoscaling describe-auto-scaling-groups --region "$AWS_REGION" \
        --query "AutoScalingGroups[?starts_with(AutoScalingGroupName, 'AWSBatch-${CE_NAME}-asg-')].AutoScalingGroupName | [0]" \
        --output text)"
    [[ -n "$ASG_NAME" && "$ASG_NAME" != "None" ]] || {
        echo "Could not find the ASG for compute environment $CE_NAME" >&2
        exit 1
    }

    JOB_START_TRUNC="$(date -u -d "@$JOB_START_EPOCH" +%Y-%m-%dT%H:%M:%S)"
    JOB_STOP_TRUNC="$(date -u -d "@$JOB_STOP_EPOCH" +%Y-%m-%dT%H:%M:%S)"

    CANDIDATES="$(aws autoscaling describe-scaling-activities --region "$AWS_REGION" \
        --auto-scaling-group-name "$ASG_NAME" --max-items 20000 |
        jq -r --arg start "$JOB_START_TRUNC" --arg end "$JOB_STOP_TRUNC" '
			[.Activities[]
				| (.Description | capture("(?<kind>Launching a new EC2 instance|Terminating EC2 instance): (?<id>i-[0-9a-f]+)"))
				+ {time: .StartTime[0:19]}]
			| group_by(.id)
			| map({
				id: .[0].id,
				launch: ([.[] | select(.kind | startswith("Launching")) | .time] | sort | first),
				terminate: ([.[] | select(.kind | startswith("Terminating")) | .time] | sort | last)
			})
			| map(select(.launch != null and .launch <= $start and (.terminate == null or .terminate >= $end)))
			| .[]
			| "\(.id) \(.launch) \(.terminate // "-")"
		')"
    [[ -n "$CANDIDATES" ]] || {
        echo "No ASG instance brackets the job's run window; $ASG_NAME's scaling-activity history may not go back that far" >&2
        exit 1
    }

    BEST_ID="" BEST_GAP=""
    while read -r cid launch terminate; do
        launch_epoch="$(date -u -d "$launch" +%s)"
        terminate_epoch="$JOB_STOP_EPOCH"
        [[ "$terminate" == "-" ]] || terminate_epoch="$(date -u -d "$terminate" +%s)"
        gap=$(((JOB_START_EPOCH - launch_epoch) + (terminate_epoch - JOB_STOP_EPOCH)))
        echo "candidate: $cid launch=$launch terminate=$terminate gap=${gap}s" >&2
        if [[ -z "$BEST_GAP" || "$gap" -lt "$BEST_GAP" ]]; then
            BEST_ID="$cid"
            BEST_GAP="$gap"
        fi
    done <<<"$CANDIDATES"
    [[ "$(wc -l <<<"$CANDIDATES")" -eq 1 ]] || echo "Multiple instances bracket the job window; picked the tightest match ($BEST_ID, ${BEST_GAP}s slack) — verify against the log stream if this matters" >&2

    INSTANCE_ID="$BEST_ID"
fi

INSTANCE_TYPE="$(aws ec2 describe-instances --region "$AWS_REGION" --instance-ids "$INSTANCE_ID" \
    --query 'Reservations[0].Instances[0].InstanceType' --output text 2>/dev/null || true)"

if [[ -z "$INSTANCE_TYPE" || "$INSTANCE_TYPE" == "None" ]]; then
    # describe-instances also drops terminated instances after a while; RunInstances is a management
    # event, so CloudTrail lookup-events keeps it for 90 days even without a trail configured.
    CT_START="$(date -u -d "@$((JOB_START_EPOCH - 1800))" +%Y-%m-%dT%H:%M:%SZ)"
    CT_END="$(date -u -d "@$((JOB_STOP_EPOCH + 1800))" +%Y-%m-%dT%H:%M:%SZ)"
    INSTANCE_TYPE="$(aws cloudtrail lookup-events --region "$AWS_REGION" \
        --lookup-attributes AttributeKey=ResourceName,AttributeValue="$INSTANCE_ID" \
        --start-time "$CT_START" --end-time "$CT_END" --output json |
        jq '.Events[].CloudTrailEvent' |
        jq -rs 'map(fromjson) | map(select(.eventName == "RunInstances")) | .[0].responseElements.instancesSet.items[0].instanceType // empty')"
fi

[[ -n "$INSTANCE_TYPE" ]] || {
    echo "Could not determine the instance type for $JOB_ID ($INSTANCE_ID)" >&2
    exit 1
}

echo "$INSTANCE_TYPE"

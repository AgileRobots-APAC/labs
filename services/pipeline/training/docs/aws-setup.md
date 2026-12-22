# AWS Batch one-time setup

Provision the shared AWS infrastructure that `labs-train submit-s3` runs on: IAM roles, a Batch compute environment and
job queue, and a developer group. **One admin does this once per AWS account.** Everyone else skips to
[README § Train on AWS Batch](../README.md#train-on-aws-batch) and only sets up their own machine.

Budget 30–45 minutes of console work. Use one AWS region for Batch, ECR, S3 and CloudWatch. Before starting, have:

- The two S3 buckets from [`.env.example`](../.env.example): `DATASET_BUCKET` and `CHECKPOINT_BUCKET`.
- Subnets (spread across availability zones) and a security group with network access to S3, ECR and CloudWatch Logs,
  through NAT or VPC endpoints.
- Your account ID (console top-right account menu).

At the end you share your filled-in `.env` with teammates. It holds resource names, not secrets, and from it
`scripts/render-aws-setup.sh` prints each teammate's `aws_batch` block and service profile.

## The identities

Each identity is scoped to only what it needs, so a mistake in one place can't reach data it shouldn't:

1. **Batch service-linked role** (`AWSServiceRoleForBatch`) - assumed by AWS Batch itself, never by your code. Lets
   Batch create and manage the compute environment's EC2, Auto Scaling, and ECS resources. Create it once; never add S3
   permissions to it. Active only while Batch is creating or scaling the compute environment.
2. **ECS instance role** (`ecsInstanceRole`) - assumed by each EC2 host Batch launches. Lets the ECS agent on that host
   join the Batch cluster, pull the private ECR image, and ship container logs. Attach AWS's managed
   `AmazonEC2ContainerServiceforEC2Role` policy; it must never get training-data access. Active for the lifetime of each
   EC2 host, selected as its instance profile when the compute environment is created.
3. **Batch job role** (`aws_batch.job_role_arn`) - assumed by the trainer container, via credentials ECS injects at the
   task-role endpoint. This is the only identity that touches training data: it reads the dataset and base model, and
   reads/writes the private per-run checkpoint prefix for resume/sync. It must never be able to write the published
   prefix. Active only inside the running trainer container, where `pipeline-artifacts` uses it to download the
   dataset/base model and `S3RunSync` uses it to restore/upload private-run checkpoints.
4. **Training service identity** - the credentials the API/control-plane process runs as: the training service role,
   assumed through the `TRAINING_SERVICE_PROFILE` profile and checked by `/health` and `labs-train doctor --service`. It
   makes every Batch API call - `AwsBatchBackend._ensure_job_definition()` registers job definitions, and
   `submit()`/`poll()`/`cancel()`/`logs()` call Batch and CloudWatch Logs - reads the finished private-run checkpoint
   and writes the published prefix in `S3ArtifactStore` reconciliation/publication, and is the only identity allowed to
   write the published checkpoint prefix. It also lists the staged datasets and reads their `meta/` objects, never the
   data or video payload: `POST /training/jobs/s3` freezes the policy contract from the dataset's `.labs-manifest.json`
   instead of trusting a caller-supplied one, preflight checks the structure against the listing, and
   `GET /training/datasets` lists what is staged. It also needs `iam:PassRole` for the Batch job role above - ideally
   conditioned on `iam:PassedToService = ecs-tasks.amazonaws.com` - because it is the one registering job definitions
   that name that role.
5. **Batch execution role** (`aws_batch.execution_role_arn`, optional) - assumed by the ECS agent on the Batch host
   _before_ the trainer container starts. Once a job definition sets `executionRoleArn`, ECS routes ECR image-pull auth,
   `secrets` resolution, and CloudWatch Logs delivery through this role exclusively - it does not fall back to the EC2
   instance role for any of the three, so the role's policy carries ECR/logs permissions unconditionally even though the
   key is only set to reach the HF_TOKEN secret. It is deliberately not the Batch job role: the job role is what the
   running trainer code can reach through the in-container credentials endpoint, so keeping secret retrieval on a
   separate role means adding a new secret here later doesn't silently also become reachable from arbitrary training
   code via STS. Only needed if a recipe requires a gated Hugging Face model/dataset; skip role 5 and the secret
   otherwise, and image pulls/logs will use the EC2 instance role from step 2 instead.

## Create the roles in the AWS Console

Do this signed in as an admin identity; it has the IAM rights the operator identity deliberately lacks. Each role's
permissions live in a template under [`iam/`](../iam), filled from the values file:

```bash
cp .env.example .env                       # fill in every <...> value, and the optional step 3b names if you need them
scripts/render-aws-setup.sh                # writes iam/rendered/*.json, prints the aws_batch block and service profile
```

The script refuses a value that is unset or still the example's `<...>`. When `BATCH_EXECUTION_ROLE_NAME` is empty it
leaves out step 3b's files and the service role's `PassOnlyBatchExecutionRole` statement, and it leaves out the secret
reads whose ARN is empty. Paste each file from `iam/rendered/` where the steps below say.

**Re-render and re-paste every policy after each upgrade.** The templates change with the service: a policy from an
older release lacks what newer features call (a service policy older than the dataset catalog cannot list the staged
datasets).

**1. Batch service-linked role.** IAM console → **Roles** → **Create role** → **AWS service** → **Use case: Batch** →
**Next** → **Create role**. No permissions to attach; AWS owns this policy. This step is skippable — the same role is
created automatically the first time you create a Batch compute environment.

**2. ECS instance role.** IAM console → **Roles** → **Create role** → **AWS service** → **Use case: EC2** → **Next**. On
the permissions page, search for and check **AmazonEC2ContainerServiceforEC2Role** → **Next** → name it
`ecsInstanceRole` → **Create role**. For an EC2 use case the console creates the matching instance profile
automatically; select it later when you create the Batch compute environment.

**3. Batch job role.** IAM console → **Roles** → **Create role** → **AWS service** → **Use case: Elastic Container
Service** → **Elastic Container Service Task** → **Next** → **Next** (no managed policy yet) → name it your
`BATCH_JOB_ROLE_NAME` → **Create role**. Open the new role → **Add permissions** → **Create inline policy** → **JSON**
tab → paste `iam/rendered/batch-job-role-policy.json` → **Next** → name it `labs-training-job-s3Policy` → **Create
policy**.

**3b. Batch execution role (optional, only for gated Hugging Face models).** Skip this if every recipe only touches
public HF repos. First store the secret: Secrets Manager console → **Store a new secret** → **Other type of secret** →
**Plaintext** tab → paste your `huggingface.co` access token → name it (e.g. `labs-training/hf-token`) → put its ARN in
`.env` as `TRAINING_AWS_BATCH_HF_TOKEN_SECRET_ARN`, set `BATCH_EXECUTION_ROLE_NAME` (e.g. `labs-training-batch-exec`),
and re-render. Then IAM console → **Roles** → **Create role** → **Custom trust policy** → paste
`iam/rendered/batch-execution-role-trust.json` → **Next** → **Next** (no managed policy yet) → name it your
`BATCH_EXECUTION_ROLE_NAME` → **Create role**. Open the new role → **Add permissions** → **Create inline policy** →
**JSON** tab → paste `iam/rendered/batch-execution-role-policy.json` → **Next** → name it
`labs-training-batch-exec-secrets` → **Create policy**. If a secret uses a non-default KMS key, also add `kms:Decrypt`
on that key's ARN to this same inline policy.

**4. Training service role.** IAM console → **Roles** → **Create role** → **Custom trust policy** → paste
`iam/rendered/training-service-role-trust.json` → **Next** → **Next** (no managed policy yet) → name it your
`TRAINING_SERVICE_ROLE_NAME` → **Create role**. Open the new role → **Add permissions** → **Create inline policy** →
**JSON** tab → paste `iam/rendered/training-service-role-policy.json` → **Next** → name it
`labs-training-service-batch-and-s3` → **Create policy**.

The trust policy delegates to the account: only identities whose own policy grants `sts:AssumeRole` on this role
(admins, and the developer group from step 5) can assume it, so onboarding a developer never edits this role. Day-to-day
control-plane operation then runs with these narrower Batch/S3/PassRole permissions instead of full admin.

Each machine runs the control plane as this role through a named AWS profile
([README § Set up this machine](../README.md#1-set-up-this-machine)), so the SDK re-assumes it before each session
expires and a 48-hour job never outlives its credentials. The profile's `source_profile` must refresh without a person,
e.g. IAM user keys without MFA: an SSO or MFA source ends in hours. The deployment supports only this path and has no
credential-snapshot fallback, because reconciliation stops when a snapshot expires.

**Why the service identity needs `PassRole`:** on submission the service registers a job definition naming the Batch job
role as `jobRoleArn`. Batch then starts the container with temporary credentials for that role; the API process never
assumes it. After the container writes `.run_complete`, the service - using its own identity, not the job role - copies
the checkpoint from the private prefix to the published prefix. IAM has no `s3:CopyObject` action, so this needs
`s3:GetObject` on the source and `s3:PutObject` on the destination; scope every `s3:ListBucket` grant with an
`s3:prefix` condition. Before each submission the service also writes the job's launch document to the private launch
prefix, its only write in the private bucket; the job role reads it from there.

**5. Developer group.** Developers run everything else as their own IAM user: `scripts/publish-image.sh`,
`scripts/stage-inputs.sh`, downloads of published checkpoints, the direct `aws` calls in `scripts/inspect-job.sh`, and
starting the control plane, which assumes the step 4 role. Job submission needs no AWS permission:
`labs-train submit-s3` authenticates to the training API with the operator bearer token, and the API acts as the service
role on its behalf. IAM console → **Policies** → **Create policy** → **JSON** tab → paste
`iam/rendered/training-developer-policy.json` → name it `labs-training-developer` → **Create policy**. Then **User
groups** → **Create group** → name it `labs-training-developers` → attach `labs-training-developer` → **Create group**,
and add each developer's IAM user.

The policy grants ECR push to `labs/*` repositories, and read/write on the dataset and base-model prefixes. It grants
read-only access to private runs and published checkpoints, read-only Batch and CloudWatch Logs inspection, and
`sts:AssumeRole` on the service role. It deliberately omits `batch:SubmitJob`, `iam:PassRole`, writes to private runs or
the published prefix, `s3:DeleteObject` and ECR repository creation. A developer therefore cannot bypass the control
plane or overwrite a published checkpoint. Create each ECR repository once as an admin (`publish-image.sh` only creates
it when it is missing). If the buckets use a customer-managed KMS key, also grant `kms:GenerateDataKey` and
`kms:Decrypt` on it.

## Create the compute environment and job queue in the AWS Console

This provisions the durable infrastructure `aws_batch.job_queue` submits into. It's separate from the disposable probe
below, which stands up and tears down its own throwaway compute environment. Create `ecsInstanceRole` (role creation
step 2 above) and choose your subnets and security group first.

The instance family is pinned by the queue, not by the job, so create **one queue per GPU family** you want to use (for
example `g7e` for the 8-GPU presets, `g6e` for single-GPU runs) and never mix families in one compute environment: a job
requests only GPUs, vCPUs and memory, so Batch places it on any listed type that fits.

**1. Launch template.** EC2 console → **Launch Templates** → **Create launch template**.

- Name: `labs-training-lt`.
- Leave **Application and OS Images (AMI)** and **Instance type** unset — Batch supplies its own ECS-optimized GPU AMI,
  and instance type is chosen by the compute environment below, not the template.
- **Advanced details** → **User data** → paste the script below verbatim, including its `multipart/mixed` wrapper: a
  plain shell script here replaces Batch's own ECS-agent bootstrap instead of running alongside it. Paste it as plain
  text; the console base64-encodes it. It formats the instance's NVMe storage, mounts it at `/scratch` with mode `1777`,
  and selects the device by its model string because the root EBS volume is also an NVMe device on Nitro instances.
- **Create launch template**.

```text
Content-Type: multipart/mixed; boundary="==BOUNDARY=="
MIME-Version: 1.0

--==BOUNDARY==
Content-Type: text/x-shellscript; charset="us-ascii"

#!/bin/bash
set -euxo pipefail
dev=$(lsblk -dpno NAME,MODEL | awk '/Amazon EC2 NVMe Instance Storage/ {print $1; exit}')
mkfs -t xfs -f "$dev"
mkdir -p /scratch
mount -o discard "$dev" /scratch
chmod 1777 /scratch

--==BOUNDARY==--
```

The instance family needs NVMe instance storage; check each size you list in its EC2 instance-type page. If a job ever
starts before the mount completes, change the part's `Content-Type` to `text/cloud-boothook`, which runs before the ECS
agent. Never set `ECS_CLUSTER` or `ECS_INSTANCE_ATTRIBUTES` here; Batch owns them.

**2. Compute environment.** Batch console → **Compute environments** → **Create**.

- Compute environment configuration: Amazon Elastic Compute Cloud (EC2) Compute environment type: **Managed**. Name:
  `labs-training-ce`. Instance role: `ecsInstanceRole` (created in role step 2). Container Insights: **Disabled**.
- Provisioning model: **On-Demand** (switch to **Spot** only once the recipe declares `supports_resume`).
- Allowed instance types: one GPU family, with every size a job's GPU count needs. A request without `vcpu` and
  `memory_mib` takes them from `aws_batch.shapes` in `config_training.yml`, whose defaults fit `g6e`, `g7e`, `p4d` and
  `p5`, and Batch picks the smallest listed size that fits:

  | GPUs | vCPU | memory_mib | `g6e`                        | `g7e`          |
  | ---- | ---- | ---------- | ---------------------------- | -------------- |
  | 1    | 16   | 120000     | `g6e.4xlarge`                | `g7e.4xlarge`  |
  | 2    | 23   | 180000     | two jobs on a `g6e.12xlarge` | `g7e.12xlarge` |
  | 4    | 46   | 360000     | `g6e.12xlarge`               | `g7e.24xlarge` |
  | 8    | 92   | 1100000    | `g6e.48xlarge`               | `g7e.48xlarge` |

  Memory is a hard limit and `vcpu` only a scheduling share, so a job alone on its instance still uses every core. A job
  no listed size can hold stays `RUNNABLE` with a `MISCONFIGURATION:` reason, and the service cancels it with that
  reason.

- Minimum vCPUs: `0`, so idle capacity costs nothing. Maximum vCPUs: your account's approved ceiling; it bounds what all
  jobs together can spend.
- Allocation strategy: **Best Fit Progressive**.
- Network: your subnets (spread across availability zones) and security group.
- Launch template: `labs-training-lt` from step 1, version `$Latest`.
- **Create compute environment**, then wait for its state to reach **Valid** before continuing.

**3. Job queue.** Batch console → **Job queues** → **Create**.

- Name: the same value you already substituted for `${TRAINING_AWS_BATCH_JOB_QUEUE}` in the training service role's
  policy (role step 4 above) — the name has to match, but the queue does not need to exist yet when you write that
  policy.
- State: **Enabled**. Priority: `1`.
- Connected compute environments: the one from step 2, order `1`.
- **Create job queue**.

A job that lands in `RUNNABLE` with no status reason after this is provisioned is the instance-family or capacity
answer, not a slow queue — cross-check the compute environment and its backing Auto Scaling group before assuming the
queue itself is broken.

## Verify with the resource probe

Before the first real job, run a throwaway job on the queue you just created. It uses a public image and no training
data, and checks the four things a training job depends on: the GPUs are pinned and visible, `/dev/shm` has the
requested size, `/scratch` is mounted and writable, and the account has capacity for the family. Run it as an admin, in
the queue's region:

```bash
export AWS_REGION=<region> QUEUE=<your job queue>

aws batch register-job-definition --cli-input-json '{
  "jobDefinitionName":"labs-probe","type":"container",
  "containerProperties":{
    "image":"public.ecr.aws/amazonlinux/amazonlinux:2023",
    "command":["bash","-c","set -x; df -h /dev/shm; nvidia-smi -L || true; df -h /scratch; touch /scratch/probe && echo scratch-writable; nproc; grep MemTotal /proc/meminfo; echo PROBE_DONE"],
    "resourceRequirements":[{"type":"VCPU","value":"8"},{"type":"MEMORY","value":"32768"},{"type":"GPU","value":"1"}],
    "linuxParameters":{"sharedMemorySize":32768},
    "volumes":[{"name":"scratch","host":{"sourcePath":"/scratch"}}],
    "mountPoints":[{"sourceVolume":"scratch","containerPath":"/scratch","readOnly":false}]
  }
}'

id=$(aws batch submit-job --job-name labs-probe --job-queue "$QUEUE" --job-definition labs-probe \
  --query jobId --output text)
aws batch describe-jobs --jobs "$id" \
  --query 'jobs[0].{status:status,reason:statusReason,stream:container.logStreamName}'
aws logs get-log-events --log-group-name /aws/batch/job --log-stream-name <stream from above> \
  --query 'events[].message' --output text
```

Raise the `GPU` value to the largest count you will train with, to check that size too. A `SUCCEEDED` job whose log
shows `nvidia-smi` listing the requested GPUs, `/dev/shm` at 32G, `scratch-writable` and `PROBE_DONE` passes. Then
deregister it with `aws batch deregister-job-definition --job-definition labs-probe:1`.

- **Stuck in `RUNNABLE` with no status reason:** no capacity for the family, not a slow queue. Check the compute
  environment and its Auto Scaling group, and do not continue until the probe runs.
- **`scratch-writable` is missing:** the launch template's user data did not run, or did not run before the ECS agent.
  Check the instance's `/var/log/cloud-init-output.log` and the launch template version the compute environment uses.
- **No log stream:** the probe definition sets no `executionRoleArn`, so logs ship through `ecsInstanceRole`. If you
  ever set one, it must be the step 3b execution role, never the Batch job role, or logs are silently lost.

**Spot quota.** Only when you switch the compute environment to Spot, look up the quota for the family:

```bash
aws service-quotas list-service-quotas --service-code ec2 \
  --query "Quotas[?contains(QuotaName,'G and VT')].[QuotaCode,QuotaName,Value]" --output table
```

Empty output means nothing was applied to the account yet; run `list-aws-default-service-quotas` with the same query.

## Job definitions are not created by hand

The application registers digest-keyed job definitions itself. Do not create a permanent training job definition by
hand. The `aws_batch` keys `job_role_arn`, `execution_role_arn` and `hf_token_secret_arn`, the image digest,
shared-memory size, and `/scratch` mount determine the definition fingerprint; GPU, vCPU, memory, timeout, and argv
remain per-job overrides. Shared memory equals the job's `memory_mib`, so each distinct memory size registers its own
definition: four per image with the default shapes, plus one per custom `memory_mib`. Setting or changing the execution
role/secrets registers a new definition revision instead of silently reusing one that predates them. Dynamically
registered revisions have no retention policy yet.

Once this is done, publish the trainer image
([README § Publish the trainer image](../README.md#2-publish-the-trainer-image)) and share your `.env` with teammates.

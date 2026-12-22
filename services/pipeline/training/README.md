# Training

Fine-tune GR00T N1.7, pi0.5 and MolmoAct2 policies on LeRobot datasets, on your own GPU workstation or on AWS Batch. The
training API validates each job before it spends GPU time, survives restarts, resumes from the last committed
checkpoint, and publishes a checkpoint that inference can load.

| I want to...                                 | Read                                                                                    |
| -------------------------------------------- | --------------------------------------------------------------------------------------- |
| Train on my workstation GPU                  | [Configure and start](#configure-and-start) → [Train locally](#train-locally)           |
| Train on AWS Batch, account already set up   | [Configure and start](#configure-and-start) → [Train on AWS Batch](#train-on-aws-batch) |
| Set up AWS Batch for the team the first time | [`docs/aws-setup.md`](docs/aws-setup.md), once per account                              |

Every run follows the same three steps from one [preset](#presets): **Preview** the resolved job, a capped smoke run,
then the full run.

## How it works

```text
         ┌──────────────┐ JobSpec ┌──────────────┐ submit ┌──────────────────────┐
 UI ────▶│ Training API │───────▶ │ Orchestrator │──────▶ │ backend              │
 CLI ───▶│ (FastAPI)    │         │ + preflight  │        │ local Docker │ Batch │
         └──────────────┘         └──────┬───────┘        └──────────┬───────────┘
                                         │                           │ poll
                        ┌────────────────┼──────────┐         ┌──────┴──────┐
                        ▼                ▼          ▼         │ Reconciler  │
                    recipes      artifact store   job store ◀─┤ (background)│
                                 local: s3: hub:   (JSON)     └─────────────┘
```

The UI and the `labs-train` CLI both submit through the API, which resolves each request into an immutable `JobSpec` and
checks every rule before any GPU time is spent. Local Docker and AWS Batch run the same trainer image, which runs
`lerobot-train` unmodified; a background reconciler tracks each job, so a service restart never orphans one. Datasets,
base models and outputs are `local:`, `s3:` or `hub:` refs, and a published output's `.labs-manifest.json` lets
[inference](../inference/README.md) refuse a checkpoint trained for another policy. See the
[component diagram](../../../docs/training-architecture.svg).

## Prerequisites

- Docker with the NVIDIA Container Toolkit, an NVIDIA GPU ([Presets](#presets) lists memory), and
  [uv](https://docs.astral.sh/uv/).
- A LeRobot v3 dataset with a `.labs-manifest.json`, from [dataset-builder](../dataset-builder/README.md) or
  `task dataset-import`. The files are hashed against it at submit and again before training.
- A Hugging Face token, for gated models such as GR00T N1.7.
- AWS Batch only: the AWS CLI v2 and your own IAM user with the permissions in the [AWS setup guide](docs/aws-setup.md).

## Model licenses

LABS ships no model weights. They are downloaded from Hugging Face, so accept each model's terms on its model card with
the account whose `HF_TOKEN` the deployment uses:

| Recipe      | Base model                                                            | License                         | Also downloaded                                                                                                                   |
| ----------- | --------------------------------------------------------------------- | ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `gr00t`     | [`nvidia/GR00T-N1.7-3B`](https://huggingface.co/nvidia/GR00T-N1.7-3B) | [NVIDIA Open Model][nvoml]      | [`nvidia/Cosmos-Reason2-2B`](https://huggingface.co/nvidia/Cosmos-Reason2-2B), its tokenizer, under the NVIDIA Open Model License |
| `pi05`      | [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base)       | [Apache 2.0][pi05-license]      | [`google/paligemma-3b-pt-224`](https://huggingface.co/google/paligemma-3b-pt-224), its tokenizer, under the Gemma terms           |
| `molmoact2` | [`allenai/MolmoAct2`](https://huggingface.co/allenai/MolmoAct2)       | [Apache 2.0][molmoact2-license] | Nothing else.                                                                                                                     |

[nvoml]: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
[pi05-license]: https://huggingface.co/docs/lerobot/main/en/pi05#license
[molmoact2-license]: https://github.com/allenai/molmoact2

A fine-tuned checkpoint stays subject to its base model's terms. [LeRobot](https://github.com/huggingface/lerobot) is
Apache 2.0, like LABS.

## Configure and start

The training service runs only as part of the station deployment, configured by two files in `deployments/<station>/`:

- `.env` (copy `.env.example`): `TRAINING_DATASETS_ROOT` (default `<DATA_ROOT>/datasets/lerobot`, where dataset-builder
  writes), `CHECKPOINTS_DIR` (base models, runs and published outputs, loaded in place by inference) and `HF_TOKEN`.
- `config_training.yml`: container and runtime limits, and the AWS Batch backend. Unknown keys are rejected at startup.

```bash
cd deployments/<station>
cp .env.example .env
task build                       # includes the trainer image labs-lerobot-train:local
task start
```

Start it with `task start`, not `tilt up` or `docker compose`: the service starts trainers on the host Docker daemon, so
the task normalises every root to the same absolute path inside and outside the container. It also writes the operator
token every `/training/*` call needs to `.secrets/training-operator-token`.

## Presets

A preset in [`examples/`](examples/) is a complete job request: recipe, dataset and output refs, image, GPU count,
train/eval split, and the hyperparameters that differ from the recipe defaults (`GET /training/recipes` lists those and
their bounds). Its name, `<recipe>-<where>-<gpus>gpu-<memory>gb.json`, says where it runs (`local` or `aws`), how many
GPUs it uses, and the per-GPU memory its `batch_size` was sized for. Per-GPU `batch_size` of each preset:

| Recipe      | 1× 32 GB | 1× 48 GB | 1× 96 GB | 8× 48 GB | 8× 96 GB |
| ----------- | -------- | -------- | -------- | -------- | -------- |
| `gr00t`     | 8        | 24       | 64       | 24       | 90       |
| `pi05`      | —        | 16       | 64       | 16       | 64       |
| `molmoact2` | 4        | 12       | 32       | 12       | 32       |

32 GB presets are `local` only, 8-GPU presets `aws` only, and 1-GPU 48/96 GB presets exist for both.

| Per-GPU memory | GPU                | AWS instance, 1 GPU / 8 GPUs   |
| -------------- | ------------------ | ------------------------------ |
| 32 GB          | RTX 5090           | —                              |
| 48 GB          | L40S, RTX 6000 Ada | `g6e.4xlarge` / `g6e.48xlarge` |
| 96 GB          | RTX PRO 6000       | `g7e.4xlarge` / `g7e.48xlarge` |

[docs/presets.md](docs/presets.md) explains how each preset was sized and how to adapt one to other hardware. Before
running one:

- `chunk_size` must match the inference deployment's `action_buffer.chunk_size`: 16 for GR00T, 30 for MolmoAct2.
- MolmoAct2 never normalizes the gripper channels, so the dataset must keep them within [-1, 1].
- The learning rate is never rescaled, so a new `gpu_count` or `batch_size` may need a new `learning_rate`.

## Train locally

Before each submission, stop inference, data collection and earlier training on the station.

After pulling service changes, rebuild the trainer image from `deployments/<station>/` with `task build-training-image`
(over 20 GB, so it is a manual resource in Tilt). An older image can reject the jobs the service writes.
`task build SERVICE=training` rebuilds only the service, not the trainer.

### Submit from the UI

Open the Data Collection UI (`http://localhost:4000`), go to **TRAINING** → **New job**:

1. **Where**: _This station_. Pick a **Preset** for your GPU and a **Dataset**.
2. **Base model**: once per recipe, choose **Stage base model** and wait for _staged_. Submission never downloads one.
3. **Run**: a new job starts as a smoke run (100 steps, two episodes per task). Once it succeeds, **Switch to full
   run**.
4. **Change settings** names the output and sets resources; **Change hyperparameters** edits the preset's values.
5. **Preview**, then **Submit**.

An output `<run-name>` publishes to `$CHECKPOINTS_DIR/<recipe>/<run-name>`, e.g. `$CHECKPOINTS_DIR/gr00t/<run-name>`.
Submission is refused if anything is already there, so pick a new name.

### Follow the job

The job page shows state, step, losses, the loss curve and the live log, and offers **Cancel job**, **Retry
publication**, **Load in inference** and **New job from this one**. Expect
`PENDING -> RUNNING -> PUBLISHING -> SUCCEEDED`. A local full run has no runtime cap, so cancel one whose step stops
advancing. **Published outputs** lists every published output and whether inference has it loaded.

### From the CLI

For agents and scripts, from `deployments/<station>` (add `--json` for the raw response):

```bash
task train -- doctor --local          # Docker, roots, GPUs and what holds them
task train -- models fetch gr00t      # or: pi05, molmoact2; then models status gr00t until READY
task train -- datasets

PRESET="examples/gr00t-local-1gpu-96gb.json --dataset local:<dataset-name> --output local:<run-name>"
task train -- submit-local $PRESET --dry-run
task train -- submit-local $PRESET --smoke
task train -- submit-local $PRESET

task train -- list
task train -- watch <job-id>
task train -- logs <job-id> --follow
task train -- progress <job-id> --csv
task train -- cancel <job-id>
task train -- artifacts refs
```

Flags such as `--gpus`, `--vcpu`, `--memory-mib` and `--image` override the preset.

The CLI wraps the HTTP API, documented at `http://localhost:3003/docs` on the station. To call `/training/*` from that
page, choose **Authorize** and paste the token from `.secrets/training-operator-token`.

### Multiple GPUs

`gpu_count` 2–8 runs single-node DDP. `backends.local.gpu_device_ids` (e.g. `['1', '2']`) pins physical GPUs.
`backends.local.nccl_p2p_disable` defaults to `true` because NCCL P2P hung on an RTX PRO 6000 station; on NVLink GPUs,
set it to `false` once a 2-GPU smoke run passes.

## Train on AWS Batch

This needs the one-time account setup in [`docs/aws-setup.md`](docs/aws-setup.md). Run the scripts below from
`services/pipeline/training/`; they read the AWS values file, `.env` in that folder, not the deployment's `.env`.

### 1. Set up this machine

Create an access key for your IAM user (IAM console → **Users** → your user → **Security credentials**) and store it:

```bash
aws configure --profile <your-profile>
```

Use the AWS values file, `services/pipeline/training/.env`, that the account setup filled in, or get it from whoever ran
that setup. Set its `TRAINING_SERVICE_SOURCE_PROFILE` to `<your-profile>` and run:

```bash
scripts/render-aws-setup.sh
```

Merge the printed `training:` block into `config_training.yml`, the profile block into `~/.aws/config`, and the
`TRAINING_SERVICE_PROFILE` line into `deployments/<station>/.env`. The source profile must refresh without a person (IAM
user keys without MFA): an SSO or MFA source expires and the service stops tracking jobs.

### 2. Publish the trainer image

Once per image change, or take the digest from whoever published it:

```bash
../lerobot/scripts/publish-image.sh        # then run the export LEROBOT_BASE_IMAGE=... line it prints
scripts/publish-image.sh                   # writes .training-image.env: the digest-pinned TRAINING_IMAGE
```

Set `backends.aws_batch.image` to the printed `TRAINING_IMAGE`.

### 3. Stage inputs to S3

Once per dataset and base-model version. Stage the base model locally first ([Train locally](#submit-from-the-ui)).

```bash
export DATASET_VERSION=<dataset-name>-v1
export BASE_MODEL_VERSION=gr00t-n1.7-3b-v1
export DATASET_DIR=<TRAINING_DATASETS_ROOT>/<dataset-name>
export BASE_MODEL_DIR=<CHECKPOINTS_DIR>/gr00t/base-models/gr00t-n1.7-3b   # or: pi05/base-models/pi05-base, molmoact2/base-models/molmoact2-base
scripts/stage-inputs.sh                    # writes .training-inputs.env: DATASET_REF, DATASET_MANIFEST_DIGEST, BASE_MODEL_REF
```

Set `backends.aws_batch.base_models.<recipe>` (here `gr00t`) to the printed `BASE_MODEL_REF`. Each version is immutable,
and every dataset file must be under 5 GiB.

### 4. Restart the deployment

Set `training.allow_cloud_submit: true` in `config_training.yml`. Anyone who can open the UI can then spend AWS money,
so restrict access to it first.

```bash
task restart
task train -- doctor --service         # credential source, expiry, stale jobs
```

### 5. Submit

In the UI's **New job**, set **Where** to _AWS Batch_, then pick an `aws` preset and a staged dataset version. Run a
preset on a queue of its recommended instance family, which the form shows. **Submit** asks you to confirm the queue,
resources and runtime cap. Give each run a unique output name: one already taken is refused with `409 output_taken`.

From the CLI, run from `services/pipeline/training/`:

```bash
source .training-inputs.env
PRESET="examples/gr00t-aws-8gpu-96gb.json --dataset $DATASET_REF --output gr00t-$DATASET_VERSION-$(date +%Y%m%d-%H%M)"
task -d ../../../deployments/<station> train -- submit-s3 $PRESET --dry-run
task -d ../../../deployments/<station> train -- submit-s3 $PRESET --smoke
task -d ../../../deployments/<station> train -- submit-s3 $PRESET
```

### 6. Follow the job

Follow it on its UI page. Expect `SUBMITTED -> RUNNING -> PUBLISHING -> SUCCEEDED`; while queued, the reason shows the
Batch state. Batch stops a job at its runtime cap, 24 h by default. On `PUBLISH_FAILED`, fix the service identity or
destination and choose **Retry publication**, which does not rerun training. For the Batch state and S3 prefixes:

```bash
export TRAINING_OPERATOR_TOKEN_FILE=../../../deployments/<station>/.secrets/training-operator-token
scripts/inspect-job.sh <job-id>
```

## Splits, eval loss and tracking

Every preset holds out 5% of each task's episodes for eval loss (`"split": {"eval_fraction": 0.05, "seed": 0}`). The
split is resolved at submit into explicit episode lists, so it is reproducible. `test_fraction` holds episodes back from
training entirely for a later evaluation.

A job whose request has a `tracking` block, such as `{"project": "labs-training", "run_name": "parity"}`, logs its train
and eval metrics to a [Trackio](https://huggingface.co/docs/trackio) store, staged with each checkpoint under the run's
`trackio/`. To open the dashboard:

```bash
# local job
TRACKIO_DIR="$CHECKPOINTS_DIR/.training/runs/<job-id>/trackio" uvx trackio@0.46.0 show

# AWS Batch job: copy the store first
aws s3 sync "s3://$TRAINING_S3_PRIVATE_BUCKET/.training/runs/<job-id>/trackio/" trackio-<job-id>/ \
  --profile "$TRAINING_SERVICE_PROFILE"
TRACKIO_DIR=trackio-<job-id> uvx trackio@0.46.0 show
```

Add `--host 0.0.0.0` to open it from another machine.

## Storage

| What                                                                   | Local (`$CHECKPOINTS_DIR/`)    | S3 (`aws_batch.storage`)                    |
| ---------------------------------------------------------------------- | ------------------------------ | ------------------------------------------- |
| Base models                                                            | `<recipe>/base-models/<name>/` | `$BASE_MODEL_BUCKET/base-models/<version>/` |
| Per-run checkpoints, `progress.jsonl`, `measurements.json`, `trackio/` | `.training/runs/<job-id>/`     | `<private_bucket>/.training/runs/<job-id>/` |
| Published output                                                       | `<recipe>/<ref>/`              | `<published_bucket>/published/<name>/`      |
| Smoke output                                                           | `<recipe>/smoke/<job-id>/`     | `published/smoke/<job-id>/`                 |

Each checkpoint, run and publication is written with a completion marker, so a restart or Batch retry resumes from the
last complete checkpoint. Nothing is deleted automatically: every checkpoint is kept, at about 25 GB each for the
current recipes, so clean up failed runs yourself, and check no deployment uses a published output before deleting it.

## Troubleshooting

- **Rejected at submit.** The message names the failing rule. Nothing was created: fix it and **Preview** again.
- **The trainer image rejects the job.** The image is older than the service: rebuild or republish it.
- **Out of memory on the GPU.** Lower `batch_size`. For pi0.5, also try `freeze_vision_encoder` or `train_expert_only`;
  for GR00T, lower `tune_top_llm_layers` or set `dtype: bfloat16`.
- **Trainer exited with code -9.** Host memory, not GPU memory, ran out: lower `num_workers`
  ([why](docs/presets.md#host-memory)).
- **_AWS Batch_ is disabled under _Where_, or `503`/`403` from `submit-s3`.** `config_training.yml` lacks the
  `backends.aws_batch` block or `training.allow_cloud_submit: true`. Fix it and `task restart`.
- **`401` on `/training/*`.** The operator token is missing or wrong.
- **Stuck in `RUNNABLE`.** No capacity: check the compute environment and the instance family the queue allows.
- **`GatedRepoError` on Batch.** Set `aws_batch.hf_token_secret_arn`
  ([`docs/aws-setup.md` step 3b](docs/aws-setup.md#create-the-roles-in-the-aws-console)).
- **Jobs stopped updating.** `task train -- doctor --service` shows the AWS credential source and expiry.

## Development

Edit `src/` with the deployment running: Tilt restarts the service on save, and running jobs survive the restart. Run
the unit suite, which also validates every example and every link in these docs, with `uv run --frozen pytest`. The
opt-in interruption test kills a real GPU training container and checks that it resumes:

```bash
export RUN_KILL_RESUME_TEST=1 KILL_RESUME_DATASET_NAME=<dataset-name> KILL_RESUME_TRAINING_IMAGE=labs-lerobot-train:local
export KILL_RESUME_GPU_DEVICE_IDS=1 KILL_RESUME_GPU_COUNT=1 KILL_RESUME_NCCL_P2P_DISABLE=1
export HF_TOKEN="$(< "$HOME/.cache/huggingface/token")"
uv run pytest tests/integration/test_docker_kill_resume.py -s -rs
```

## Known limitations

- **No GPU lease.** Inference, data collection or another job can take the GPU while a local job runs. The UI checks the
  GPU load only at submit, and the CLI and API not at all.
- **One shared token, no login.** Anyone who can open the UI can train, on AWS Batch too when it is enabled.
- **Nothing is deleted.** Checkpoints, outputs and Batch job definitions accumulate.
- **No live progress on AWS Batch.** Its loss curve is current as of the latest checkpoint.
- **No shared Trackio dashboard.** Each job keeps its own local store.

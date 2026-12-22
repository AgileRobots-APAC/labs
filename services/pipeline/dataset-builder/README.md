# Dataset Builder Service

Turns processed MCAP episodes (the output of `data-processor`) into a dataset that a training job can consume.

```
data/processed_episodes/YYYY/MM/DD/<uuid>/mcap/mcap_0.mcap   ──►   data/datasets/<format>/<dataset-name>/
```

Run it from the **repository root** with `task dataset-builder-create`. The task builds the Docker image, mounts
`./data` and `./deployments` into the container, and runs the builder there.

## Task variables vs. CLI flags

You can set an option in two ways, and you can mix them in one command:

| Style                        | Example                           | Where it goes                          |
| ---------------------------- | --------------------------------- | -------------------------------------- |
| **Task variable** (CAPITALS) | `POLICY_TYPE=gr00t TO=2026-10-26` | Before `--`                            |
| **CLI flag** (`--lowercase`) | `--verbose`                       | After `--`, passed straight to the CLI |

- The common options have a Task variable. For example, `FROM=2026-05-01` becomes `--from 2026-05-01`. The
  [full reference](#reference) shows which variable maps to which flag.
- Any flag **without** a Task variable (`--policy-contract`, `--verbose`) goes after `--`.
- `EPISODE_ID` and `EXCLUDE_ID` take a comma-separated list, such as `EXCLUDE_ID=<uuid-1>,<uuid-2>`. The task turns it
  into one repeated flag per ID.

```bash
task dataset-builder-create DATASET_NAME=my-dataset POLICY_TYPE=gr00t FROM=2026-05-01 -- --verbose
#                           └─────────────────── Task variables ────────────────────┘    └─ CLI ─┘
```

`DATASET_NAME` and `POLICY_TYPE` are required.

## Recipes

Run each recipe with `DRY_RUN=1` first. A dry run lists the episodes that match without converting them.

### LeRobot dataset for pi0.5

```bash
task dataset-builder-create \
  DATASET_NAME=my-dataset-pi05 \
  FORMAT=lerobot \
  DEPLOYMENT_DIR=/workspace/deployments/fr3_duo_example \
  POLICY_TYPE=pi05 \
  TO=2026-10-26 \
  EXCLUDE_ID=<uuid-1>,<uuid-2>
```

The builder reads the policy contract `<DEPLOYMENT_DIR>/config_contract_pi05.yml`, writes the dataset to
`data/datasets/lerobot/my-dataset-pi05/`, and skips the two excluded episodes.

### Other common cases

```bash
# Preview which episodes would be used
task dataset-builder-create DATASET_NAME=my-dataset POLICY_TYPE=gr00t FROM=2026-10-01 DRY_RUN=1

# Only episodes whose task description contains "pick red box" (case-insensitive), failed ones included
task dataset-builder-create DATASET_NAME=pick-red POLICY_TYPE=gr00t TASK_DESC="Pick red box" INCLUDE_FAILED=1

# Only specific episodes
task dataset-builder-create DATASET_NAME=two-eps POLICY_TYPE=gr00t EPISODE_ID=<uuid-1>,<uuid-2>

# One explicit MCAP file instead of discovering episodes (filters cannot be combined with this)
task dataset-builder-create DATASET_NAME=single POLICY_TYPE=gr00t \
  INPUT_MCAP=/workspace/data/processed_episodes/2026/05/01/<uuid>/mcap/mcap_0.mcap
```

### Finding defective episodes

If a build stops on one broken episode, run `src/find_defect_episodes.py` manually: it runs only the extraction step on
every episode (no video encoding, nothing written) and lists the ones that fail:

```bash
task dataset-builder-run CMD='uv run python src/find_defect_episodes.py --deployment-dir /workspace/deployments/<name> --policy-type gr00t'
```

`--deployment-dir` and `--policy-type` are required and pick the same contract as the build. It takes the builder's
discovery filters (`--from/--to`, `--task`, `--episode-id`, `--exclude-id`, `--limit`, `--include-failed`): pass the
same ones as the build it should mirror, or it checks a different set of episodes. `--workers N` (default 4) sets the
parallelism; lower it if a worker runs out of memory. The summary ends with a ready-made `EXCLUDE_ID=...` to add to
`task dataset-builder-create`.

## How the builder decides what goes into the dataset

### 1. Which episodes are used

By default, the builder scans `/workspace/data/processed_episodes/` (that is, `./data/processed_episodes/` on the host).
It keeps only episodes that match every filter you set:

| Task variable    | CLI flag           | Effect                                                                                                 |
| ---------------- | ------------------ | ------------------------------------------------------------------------------------------------------ |
| `FROM` / `TO`    | `--from` / `--to`  | Episode date (taken from the directory path) on or after / on or before, both inclusive. `YYYY-MM-DD`. |
| `INCLUDE_FAILED` | `--include-failed` | Also use episodes labelled as failed in `episode_metadata.json`.                                       |
| `EPISODE_ID`     | `--episode-id`     | Use only these UUIDs (comma-separated in the variable).                                                |
| `EXCLUDE_ID`     | `--exclude-id`     | Skip these UUIDs (comma-separated in the variable).                                                    |
| `TASK_DESC`      | `--task`           | Case-insensitive substring match on the episode's `task_description`.                                  |
| `LIMIT`          | `--limit`          | Keep at most N episodes, after all other filters.                                                      |

**Only reviewed episodes are used.** An episode needs a `label` in its `episode_metadata.json`: `REVIEW_SUCCESS` is
always used, `REVIEW_FAILED` only with `INCLUDE_FAILED`. An episode that nobody reviewed is always skipped, so review
new episodes first if a build finds none.

`INPUT_MCAP` / `--input` sets the MCAP files explicitly and skips discovery. You can't combine it with the filters
above, `EPISODES_DIR` or `DRY_RUN`.

### 2. Which policy contract is used

The policy contract determines what the dataset contains: cameras, state and action segments, dtype and frame rate. The
builder looks for it at:

```
<DEPLOYMENT_DIR>/config_contract_<policy-type>.yml
```

| Setting       | Default                                  | How to change it              |
| ------------- | ---------------------------------------- | ----------------------------- |
| Deployment    | `/workspace/deployments/fr3_duo_example` | `DEPLOYMENT_DIR=...`          |
| Policy type   | None; required                           | `POLICY_TYPE=gr00t`           |
| Contract file | Derived from the two rows above          | `-- --policy-contract <path>` |

> **Check the deployment.** The default `DEPLOYMENT_DIR` is probably wrong for your setup. The policy type has no
> default because it decides whether `meta/modality.json` is written and is recorded in the dataset's manifest, which
> training checks against its recipe.

`DEPLOYMENT_DIR` is a **container** path, so it starts with `/workspace/deployments/`. It is not the host path
`./deployments/`.

### 3. Where the output is written

`/workspace/data/datasets/<format>/<dataset-name>`, which is `./data/datasets/<format>/<dataset-name>` on the host and
where training looks for it. `DATASET_NAME` is the only part you choose.

## Reference

Every option of `task dataset-builder-create`. Options that have no Task variable go after `--`.

| Task variable    | CLI flag            | Default                                              | Description                                                       |
| ---------------- | ------------------- | ---------------------------------------------------- | ----------------------------------------------------------------- |
| `DATASET_NAME`   | `--dataset-name`    | required                                             | Dataset name; also sets the output directory                      |
| `FORMAT`         | `--format`          | `lerobot`                                            | Dataset format; also selects the Docker image                     |
| `DEPLOYMENT_DIR` | `--deployment-dir`  | task: `/workspace/deployments/fr3_duo_example`       | Deployment that holds the policy contracts                        |
| `POLICY_TYPE`    | `--policy-type`     | required                                             | Picks `config_contract_<policy-type>.yml`, e.g. `gr00t`           |
| —                | `--policy-contract` | `<deployment-dir>/config_contract_<policy-type>.yml` | Explicit contract path                                            |
| `EPISODES_DIR`   | `--episodes-dir`    | `/workspace/data/processed_episodes`                 | Root of the processed episodes tree                               |
| `FROM`           | `--from`            | —                                                    | Start date, inclusive (`YYYY-MM-DD`)                              |
| `TO`             | `--to`              | —                                                    | End date, inclusive (`YYYY-MM-DD`)                                |
| `TASK_DESC`      | `--task`            | —                                                    | Task description substring (flag repeatable)                      |
| `EPISODE_ID`     | `--episode-id`      | —                                                    | Include episode UUIDs (variable comma-separated, flag repeatable) |
| `EXCLUDE_ID`     | `--exclude-id`      | —                                                    | Exclude episode UUIDs (variable comma-separated, flag repeatable) |
| `LIMIT`          | `--limit`           | —                                                    | Maximum number of episodes                                        |
| `INCLUDE_FAILED` | `--include-failed`  | off                                                  | Set to `1` to include failed episodes                             |
| `DRY_RUN`        | `--dry-run`         | off                                                  | Set to `1` to list matches without converting                     |
| `INPUT_MCAP`     | `--input`, `-i`     | —                                                    | One MCAP file (repeat the flag for more); no filters allowed      |
| —                | `--verbose`, `-v`   | off                                                  | Verbose logging                                                   |

Environment variables for the volume mounts: `DATA_ROOT` (default `./data`) and `DEPLOYMENTS_ROOT` (default
`./deployments`).

To see the complete CLI help, run:

```bash
task dataset-builder-run CMD="./entrypoint.sh --help"
```

### Other tasks

| Task                                                                           | Purpose                                                                             |
| ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------- |
| `task dataset-builder-run [FORMAT=...]`                                        | Opens a shell in the builder container, or runs `CMD="..."` there                   |
| `task dataset-import SOURCE=... DATASET_NAME=... CONTRACT=... POLICY_TYPE=...` | Imports a dataset that the builder did not produce and gives it a verified manifest |
| `task build SERVICE=dataset-builder`                                           | Builds every model-family image                                                     |

## Running without Task

Inside the container, or locally with `uv`, every option is a CLI flag. The CLI needs `--policy-type` and either
`--deployment-dir` or `--policy-contract`. Outside the container, set the `DATASETS_ROOT` environment variable (default
`/workspace/data/datasets`) to where datasets should be written:

```bash
uv run src/main.py \
  --dataset-name my-dataset \
  --deployment-dir /workspace/deployments/fr3_duo_example \
  --policy-type gr00t \
  --from 2026-05-01 --to 2026-05-31
```

With plain Docker:

```bash
docker run --rm \
  -v "$PWD/data:/workspace/data" \
  -v "$PWD/deployments:/workspace/deployments" \
  registry.localhost/labs/dataset-builder-lerobot:latest \
  ./entrypoint.sh --dataset-name my-dataset --deployment-dir /workspace/deployments/fr3_duo_example --policy-type gr00t
```

## Policy contract fields

Each contract member the builder reads, and what it controls in the dataset. `meta/modality.json` is generated from the
contract. The builder rejects any episode that lacks data for one of the declared segments.

| Contract                     | Effect on the dataset                                                           |
| ---------------------------- | ------------------------------------------------------------------------------- |
| `policy.control_rate_hz`     | Resampling target; change the rate here, the builder has no override            |
| `policy.dtype`               | dtype of every state/action column and feature                                  |
| `cameras[].topic`            | Live image topic; the `.../compressed_video` stream to read is derived from it  |
| `cameras[].policy_key`       | `observation.images.<policy_key>` feature and video directory                   |
| `state[]` / `action[]` order | Concatenation order of `observation.state` and `action`                         |
| `state[].policy_key`         | `observation.state.<policy_key>` column, and its span in `meta/modality.json`   |
| `state[].field`              | Which JointState array is read (`position` / `velocity` / `effort`)             |
| `state[].element_names`      | Elements a segment contributes, reordered against the message's own `name` list |
| `annotations[]`              | `annotation.<policy_key>` columns in the Parquet and `meta/modality.json`       |

## Notes for maintainers

- `FORMAT=lerobot` writes a LeRobot v3.0 dataset: Parquet observations, MP4 videos and real statistics. New formats plug
  in behind the same CLI and service interface; see `src/services/dataset_builder.py`.
- The input must already contain `foxglove.CompressedVideo` messages. Use the output of `data-processor`, not raw
  `data-recorder` output.
- Each model family is an extra with its own image. It pins its library `==` to the version locked by the inference
  sidecar, so a dataset is written by the same library version that serves it. `task pin-check` fails on drift.
- torch comes from the CPU wheel index, because the builder never uses a GPU.
- `dataset-builder` is kept separate from `data-processor` so that dataset formats can evolve independently of the
  episode processing daemon.

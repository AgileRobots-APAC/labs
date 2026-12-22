# Inference

Runs GR00T N1.7 (`gr00t`), π0.5 (`pi05`) and MolmoAct2 (`molmoact2`) policies on a real FR3 station. The engine reads
camera and robot-state topics, gets actions from a policy served by the [`lerobot`](../lerobot/README.md) GPU sidecar,
and publishes them to the follower topics the `controller-coordinator` executes. Checkpoints come from local disk, the
Hugging Face Hub or S3, including the outputs of [training](../training/README.md).

## How it works

```text
 camera / state topics ──▶ ┌────────────────────────────┐   gRPC    ┌─────────────────────┐
 instruction ────────────▶ │ inference engine (ROS 2)   │ ────────▶ │ lerobot sidecar     │
                           │ observation adapter        │ ◀──────── │ weights on the GPU  │
 UI / HTTP :3004 ────────▶ │ action buffer + remapping  │  actions  └─────────────────────┘
                           └─────────────┬──────────────┘
                                         │ follower topics + coordinator handshake
                                         ▼
                              controller-coordinator ──▶ franka-robot, robotiq-gripper
```

The engine holds no weights and needs no GPU, so a bad checkpoint cannot take down the control loop. A
`config_contract_<type>.yml` per policy type maps station topics to the policy's inputs and outputs and sets the control
rate; training uses the same contract, so a checkpoint and the station agree on the layout. The engine subscribes to
every mounted contract's topics at startup, so all contracts must be mounted then, and contracts sharing a topic must
agree on its type. See the [component diagram](../../../docs/inference-architecture.svg).

| State       | Meaning                                                                                |
| ----------- | -------------------------------------------------------------------------------------- |
| `IDLE`      | No policy loaded                                                                       |
| `LOADING`   | A policy is being built on the sidecar                                                 |
| `PAUSED`    | Policy loaded, nothing published to the robot. Every load, reset and failure ends here |
| `STARTING`  | Moving the arms to the policy's first action before handing over control               |
| `RUNNING`   | Publishing policy actions at the control rate                                          |
| `RESETTING` | Moving the arms to the station home pose                                               |

## Configure and start

The service starts with the station deployment (`task start` in `deployments/<station>/`), configured there by:

- `.env` (copy `.env.example`): `CHECKPOINTS_DIR`, the checkpoints root shared with training; `HF_TOKEN`, for Hub
  checkpoints and the gated assets GR00T and π0.5 download ([licenses](../training/README.md#model-licenses)); and
  `INFERENCE_AWS_PROFILE`, only for `s3:` checkpoints.
- `config_inference.yml`: sidecar endpoints, control topics, the reset home pose, and the safety timeouts. Under
  `checks`, `max_obs_age_s` (default 0.2 s) is the oldest input accepted at load, start and every control step. Under
  `policy`, keep `load_timeout_s` (default 600 s) above the slowest real load, since the sidecar discards a late one; a
  Predict slower than `predict_timeout_s` (default 5 s) pauses the engine.
- `config_contract_<type>.yml`: the policy contracts.

## Running a policy

Open the Data Collection UI (`http://localhost:4000`) and go to **INFERENCE**:

1. **Change model**: pick the policy type, then a checkpoint on disk, and **Load this checkpoint**. A training job's
   **Load in inference** opens this list on its output, which is staged first if it is not on disk yet. The engine waits
   for fresh inputs, checks the joint order, and lands `PAUSED`.
2. **Start** moves the arms at bounded speed to the policy's first action, then hands over control (`RUNNING`).
3. **Pause** (or `Escape`) stops publishing and keeps the policy loaded.
4. **Reset to home** moves the arms to the station home pose, so the next start begins in distribution.
5. **Unload** releases the robot and drops the policy.

Set the language instruction under **Instruction** at any time. A new policy can be loaded from `PAUSED`, never while
`RUNNING`; if it fails, the previous one stays loaded.

The engine pauses on its own, naming the reason, when an input topic goes missing or stale, a coordinator leaves
`FOLLOWING` (for example on a robot fault), or a control step fails. Resuming is always an explicit **Start**.

**Reset to home** needs an `inference.reset` block in `config_inference.yml`, as in the
[example station](../../../deployments/fr3_duo_example/config_inference.yml). It lists a home for every teleop device of
`config_station.yml`: arm joints `j1`–`j7` in radians, and gripper open fraction from 0 (closed) to 1 (open), or `null`
to leave the gripper where it is.

Grippers move as soon as a reset starts, so an open home releases anything held. Start and reset briefly pass through
gravity compensation, so an arm under a payload can sag.

## Checkpoints

A checkpoint is staged into `$CHECKPOINTS_DIR/<type>/` before it loads, so a long download never blocks the engine:

| Ref                             | Staging                                              |
| ------------------------------- | ---------------------------------------------------- |
| `local:<path>`                  | Must already exist; a `.tar` is extracted next to it |
| `hub:<repo>@checkpoints/<step>` | Downloads that step of the Hub repository            |
| `hub:<repo>@root`               | Downloads the whole repository                       |
| `s3:<bucket>/<prefix>`          | Downloads a prefix that has a completion marker      |

The UI lists checkpoints already on disk, plus a training output opened through its job's **Load in inference**, `s3:`
included. To stage any other Hub or S3 ref, call the API, then load it from the UI:

```bash
curl -X POST localhost:3004/inference/checkpoints -H 'content-type: application/json' \
  -d '{"type": "gr00t", "ref": "hub:<repo>@checkpoints/<step>"}'
curl "localhost:3004/inference/checkpoints?type=gr00t&ref=hub:<repo>@checkpoints/<step>"   # until READY
```

- **Base config.** A checkpoint must carry its base model's files under `pretrained_model/base_model_config/`, as
  training writes them. For an older or imported GR00T checkpoint, copy `config.json`, `processor_config.json`,
  `statistics.json` and `embodiment_id.json` from the N1.7 base it was fine-tuned from.
- **Compatibility.** A load is refused when a training output was trained for another policy type or contract. A
  contract mismatch alone can be overridden with **Load anyway**. Every checkpoint training publishes carries the
  manifest this check reads; an external one, from the Hub or imported, loads without it, marked "Provenance unknown".

## Control API

`http://127.0.0.1:3004/docs` serves the OpenAPI UI. The UI drives these; agents and scripts can too:

| Method and path                        | Effect                                                          |
| -------------------------------------- | --------------------------------------------------------------- |
| `GET /inference/status`                | State, policy, checkpoint, instruction, `pause_reason`          |
| `POST /inference/checkpoints`          | `{type, ref}`: start staging. `GET` with `?type=&ref=` polls it |
| `GET /inference/checkpoints/available` | `?type=`: checkpoints on disk                                   |
| `POST /inference/load`                 | `{type, checkpoint: <relative_ref>, allow_contract_mismatch}`   |
| `POST /inference/start`                | Engage; `409` with the reason if refused                        |
| `POST /inference/pause`                | Stop commanding                                                 |
| `POST /inference/reset`                | Move to home and land `PAUSED`                                  |
| `POST /inference/unload`               | Release the coordinators and drop the policy                    |
| `POST /inference/instruction`          | `{instruction}`: replace the language instruction               |
| `GET /readyz`                          | Input readiness of each policy, with missing and stale topics   |

The ROS 2 topics `inference.extra_topics.instruction_topic` (`std_msgs/String`) and `pause_topic` (`std_msgs/Bool`,
pauses on `true`) do the same for non-UI producers.

## Troubleshooting

| Symptom                     | Likely cause                                                   | Check                                                      |
| --------------------------- | -------------------------------------------------------------- | ---------------------------------------------------------- |
| A policy's inputs not ready | A camera or robot-state topic is missing or stale              | The topics the **Change model** dialog lists, or `/readyz` |
| Staging ends in `ERROR`     | The local path is missing, or Hub or S3 access is denied       | Its message; `HF_TOKEN` or `INFERENCE_AWS_PROFILE`         |
| Load fails                  | The sidecar cannot build the policy                            | `docker logs lerobot`, e.g. a missing base config          |
| Load is refused             | The checkpoint was trained for another policy type or contract | The mismatches in the message                              |
| Start is refused            | Inputs are stale, or a coordinator is not ready                | The message; `/left/controller_coordinator/state`          |
| The engine pauses by itself | Stale input, a coordinator left `FOLLOWING`, or a failed step  | The pause reason in the UI                                 |

## Known limitations

Run inference only with an operator watching the robot and the emergency stop in reach.

- **No authentication.** Anyone who can open the UI can move the robot.
- **No control arbitration.** Any client can take or stop control, and data-collection teleop publishes to the same
  topics. Make sure nothing else commands the arms.
- **No action limits in the engine.** Only the first action is approached at bounded speed; after that, limits are the
  controller's and the robot's.
- **Pause does not command a hold.** The controller keeps the last target it received.
- **External checkpoints get only a shape check.** Without a training manifest, only the widths and image sizes in their
  `config.json` are checked, so weights with another joint order or units move wrongly.
- **Staleness is arrival time.** A driver republishing a frozen frame is not detected.
- **Nothing deletes old checkpoints** from the checkpoint directory.

## Development

A new LeRobot policy type needs a `LEROBOT_POLICY_TYPES` entry in
[`src/policies/registry.py`](src/policies/registry.py), its contract file, and the matching extra in the sidecar image.
The gRPC stubs are generated at image build from [`inference.proto`](../packages/pipeline-wire/proto/inference.proto),
shared with the sidecar.

The unit suite needs no ROS, gRPC server, GPU or generated stubs:

```sh
uv run --frozen pytest
```

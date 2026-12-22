# LeRobot Sidecar

Serves the LeRobot **0.7.0** policy tier behind the prototype's gRPC `PolicyService` contract. Wraps `PreTrainedPolicy`,
holding the weights and each session's temporal queue in-process; the inference engine is a thin client. Served: **GR00T
N1.7** (`gr00t`), **π₀.₅** (`pi05`) and **MolmoAct2** (`molmoact2`); any other LeRobot-native type is a one-line engine
registry entry with no new sidecar code.

## Why a separate image

The engine runs on ROS 2 with no torch; this tier needs `torch`/`transformers`/`diffusers` and a GPU. Keeping it out of
the control engine also gives the control loop crash isolation from a bad checkpoint. LeRobot loads weights in-process,
so this sidecar _is_ the model server.

## Interface

gRPC `PolicyService` (`Load`/`Reset`/`Predict`/`Unload`) on `lerobot.grpc_endpoint` (default `127.0.0.1:50252`, loopback
only). `Load` carries `policy_type` (the LeRobot type) and a `checkpoint` ref the engine has already staged under
`<checkpoints_mount_dir>/<policy_type>/`; per-model knobs (`embodiment_tag`, `num_inference_steps`) ride in
`LoadRequest.kwargs`. Frames arrive JPEG-compressed and are decoded once when building the LeRobot frame.

Most models load the standard LeRobot way: `get_policy_class(policy_type).from_pretrained(checkpoint_dir)`. A model that
needs custom loading gets an entry in `src/policy_loaders.py`. That entry returns the policy, plus any corrections to
settings recorded in the checkpoint's saved input-preparation steps:

- `gr00t` skips reading its 6.5 GB base weights.
- `molmoact2` (`src/molmoact2_policy.py`): a fine-tune records its trainer's base mount, which does not exist here, so
  it builds on the base staged under `<checkpoints>/molmoact2/base-models/molmoact2-base`, or else on the pinned
  `allenai/MolmoAct2` revision, and points the saved input packer at the same base.

`predict_action_chunk()` returns the raw `(B, T, D)` chunk, bare or as the `action` of a `PolicyOutput` (any prediction
beside it is dropped); the wrapper drops the batch dim and splits the flat `D` into per-station `(T, width)` slices by
the configured `renaming.action` layout (widths from `config_inference.yml`). The engine's `BlendingActionBuffer` drains
the `T > 1` chunk — so no RTC backend is used here.

## Dependencies

Pin the **explicit** policy extras served (`lerobot[groot,pi,molmoact2]`) + `grpcio-dep`. **Never `lerobot[all]`**: it
pulls robots/sim (326 vs 118 pkgs) and caps `grpcio`/`protobuf` via `reachy2`. No `flash-attn` is required (optional
perf add-on only).

## Secrets / access

`Load` pulls model assets from the HF Hub, including **gated** repos: `pi05` needs `google/paligemma-3b-pt-224`, `gr00t`
needs `nvidia/Cosmos-Reason2-2B` (tokenizer). Set `HF_TOKEN` in the sidecar env **and** accept each repo's license on
the Hub for that account, or `Load` fails with an access error. `molmoact2` also pulls its base `allenai/MolmoAct2`
unless one is staged. Air-gapped stations must pre-stage these alongside the checkpoint.

## Verify during bring-up

The exact LeRobot 0.7.0 symbols in `src/policy_wrapper.py` and `src/policy_loaders.py` (`get_policy_class`,
`from_pretrained`, `make_pre_post_processors`, `predict_action_chunk`, `reset`, and the batch key names) are transcribed
from the docs + the old pipeline and must be confirmed against the installed wheel. Also confirm the deployment's
observation_adapter + `renaming` match the checkpoint's `modality.json` (state width / camera set) before enabling
motion.

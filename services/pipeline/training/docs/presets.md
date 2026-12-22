# Preset sizing

How each preset in [README § Presets](../README.md#presets) was sized, with the measurements behind it, and how to adapt
one to other hardware. Read it before retuning a preset or sizing one for new hardware.

## GR00T N1.7 (3B)

Every GR00T preset trains the projector, the diffusion action head, and the top 4 VLM decoder layers
(`tune_top_llm_layers: 4`) at learning rate 1e-4, and evaluates on up to 4096 samples. NVIDIA's
[hardware guide](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/hardware_recommendation.md) gives 40 GB
as the minimum for fine-tuning. Training only the projector and action head peaks at about 35 GB per GPU, and unfreezing
more of the VLM costs more on top of that.

- The iteration presets train on the same data as `gr00t-local-1gpu-96gb`: 20k steps × 64 = 1.28M samples, with a
  checkpoint every 320k samples and an eval every 64k. The 48 GB presets run batch 24 for 40k steps, a checkpoint every
  10k and an eval every 2k: 960k samples, three quarters of the 96 GB presets' data.
- `gr00t-aws-8gpu-96gb` is for full-scale production fine-tuning on large datasets. Its 20k steps × 720 = 14.4M samples
  are about 11× the iteration presets: a 50k-frame dataset (200 episodes of 250 frames) would be seen about 290 times,
  against about 25 locally. On a smaller dataset, lower `steps`, `save_freq` and `eval_steps` together, or iterate
  locally first.
- A 32 GB card such as the RTX 5090 is below NVIDIA's minimum. Use `gr00t-local-1gpu-32gb`, which sets
  `dtype: bfloat16`. The default `float32` keeps all 3.1B parameters in fp32, and 1.6B trainable ones need about 32 GB
  for weights, gradients and AdamW state alone, so even `batch_size` 1 runs out of memory at the first optimizer step.
  bf16 parameters roughly halve that, at some precision cost versus NVIDIA's fp32 recipe.
- `gr00t-local-1gpu-96gb` uses `batch_size` 64. `gr00t-aws-8gpu-96gb` uses 90 per GPU, close to what 96 GB holds, for an
  effective batch of 720. If it runs out of memory, go back to 64.
- `chunk_size` and `n_action_steps` stay equal at 16. They must match the `action_buffer.chunk_size` of the inference
  deployment that will load the checkpoint.

## pi0.5 (~3B)

openpi reports more than 70 GB for full fine-tuning and a reference batch of 32 at learning rate 2.5e-5 for 30k steps;
LeRobot's [pi0.5 guide](https://huggingface.co/docs/lerobot/pi05) runs batch 64 on one 80 GB GPU. Every pi0.5 preset
uses `dtype: bfloat16`.

- The 48 GB presets also enable `gradient_checkpointing` and `freeze_vision_encoder` to fit one GPU.
- The 96 GB presets train the vision encoder at LeRobot's batch of 64 with `gradient_checkpointing`, for 15k steps: the
  same 960k samples as openpi's 30k × 32, at its learning rate. Without `gradient_checkpointing`, even batch 16 runs out
  of memory on 96 GB.
- Measured on one RTX PRO 6000: batch 64 peaks at 61 GiB allocated and 66,800 MiB in `nvidia-smi`. Throughput is 8
  samples/s at batch 32, 64 and 96 alike, so a larger batch only changes the gradient, not the speed.
- `pi05-aws-8gpu-96gb` keeps the single-GPU learning rate at an effective batch of 512.
- `train_expert_only: true` goes further by freezing the whole VLM.
- Measured on one L40S (`g6e.4xlarge`) with the vision encoder frozen: batch 8, 16 and 24 peak at 32,461, 34,547 and
  37,865 MiB in `nvidia-smi` (70–82% of 46,068 MiB), all at about 4.7 samples/s. Training the vision encoder instead
  fits only batch 8 (39,663 MiB, 86%) at 4.0 samples/s.
- Measured on eight L40S (`g6e.48xlarge`): batch 16 per GPU peaks at 41,067 MiB per GPU (89%), about 6.5 GB above one
  GPU, and the step doubles to 6.98 s, so eight L40S train only 3.9× faster than one.
- Every 48 GB preset therefore runs batch 16 per GPU for 15k steps, the same 240k samples per GPU as 8 × 30k: about 14 h
  on one L40S and 29 h on eight. Moving between them changes only `gpu_count`, since a larger single-GPU batch would not
  fit eight GPUs and would not train faster.

## MolmoAct2

It fine-tunes from the original `allenai/MolmoAct2` weights with LoRA adapters on the VLM (`train_mode_vlm: lora`) and a
fully trained action expert, in bf16 with `gradient_checkpointing`. Under `lora` every parameter group peaks at
upstream's fixed 5e-5, and `learning_rate` only sets the floor of the cosine decay, which spans the run's `steps`: each
group ends at its peak × 1e-6 / `learning_rate`, so 5e-6 at the presets' 1e-5.

- The 32 GB preset runs 20k steps with a checkpoint and an eval every 5k. The 48 GB presets, 8-GPU included, run batch
  12 for 15k steps, every 3k: 180k samples per GPU against the 160k of 8 × 20k, in about 27 h on one L40S. The 96 GB
  presets run batch 32 for 10k steps, every 2k: the same 320k samples per GPU as 16 × 20k, in about 22 h on one GPU.
  `learning_rate` stays at 1e-5, because under `lora` it does not set the peak, so the larger batches run at the same
  rate with fewer updates.
- `molmoact2-local-1gpu-32gb`: 20k steps at batch 4 on an RTX 5090 took 7.4 h. Batch 6 just fits 32 GB and 7 does not.
- Measured on one L40S: batch 12 peaks at 29.5 GiB allocated and 36,589 MiB in `nvidia-smi`, and batch 16 at 43,557 MiB,
  over 90% of the card. Throughput is 1.9 samples/s at batch 8, 12 and 16 alike.
- Measured on eight L40S: batch 12 per GPU peaks at 39,745 MiB per GPU (86%), about 3 GB above one GPU, at 13 samples/s,
  6.9× one L40S, so `molmoact2-aws-8gpu-48gb` takes about 30 h. MolmoAct2 has not run on eight RTX PRO 6000, so run
  `molmoact2-aws-8gpu-96gb` with `--smoke` first.
- Measured on one RTX PRO 6000: batch 32 peaks at 54 GiB allocated but 91,353 MiB in `nvidia-smi`, because of allocator
  fragmentation, and batch 48 runs out of memory. Throughput is 4 samples/s at batch 16 and 32 alike.
- `chunk_size` and `n_action_steps` stay at MolmoAct2's own 30, the `action_buffer.chunk_size` of its inference
  contract.
- `setup_type` and `control_mode` are prompt text that describes the robot and its action space. The defaults describe
  the FR3 Duo's absolute joint positions.
- The gripper channels are never normalized, so the dataset must keep them within [-1, 1].

## Batch size and learning rate

### Effective batch and learning rate

`batch_size` and `num_workers` are per process. With more than one GPU, each GPU is a process, so the effective batch is
`batch_size × gpu_count`, and the data workers total `num_workers × gpu_count`. The learning rate is never rescaled for
you. A variant that changes `gpu_count` or `batch_size` changes the effective batch, and may need a new `learning_rate`.
For example, `gr00t-aws-8gpu-96gb` keeps GR00T's single-GPU learning rate of 1e-4 at an effective batch of 720.

### Data workers

Keep `num_workers × gpu_count` below the vCPUs it runs on. On AWS Batch a job's `vcpu` is a scheduling share, not a cap,
so a job alone on its instance uses every core: the 1-GPU AWS presets run 12 workers on a 16-vCPU `g6e.4xlarge`, and the
8-GPU ones 16 per GPU (128) on a 192-vCPU `g7e.48xlarge`. A local job is capped at its `vcpu`, which defaults to the
workstation's cores: the 96 GB local presets run 16 workers and the 48 GB ones 8, for a CPU with at least 18 and 10
threads per GPU. On a smaller CPU, set threads − 2 per GPU. The pi0.5 96 GB presets are the exception, at 8 workers per
GPU: an 8 s step leaves the loaders over a thousand times faster than needed, and each worker costs host memory. To see
whether a job waits on data, compare `data_s` with `updt_s` in its training log: when `data_s` is more than a small
fraction of `updt_s`, the GPU is idle waiting for workers.

### Host memory

Host memory grows with `batch_size × num_workers`, keeps growing for the first few thousand steps as each worker opens
more of the dataset's videos, and doubles during an eval: the eval loader starts its own `num_workers` at the same batch
while the training workers stay alive. pi0.5 at batch 64 with 16 workers took host memory from 74 to 115 GiB over 3000
steps and exceeded a 125 GiB workstation at its first eval; at large batches, lower `num_workers` before `batch_size`.

### Measuring a run

Each run records `batch_size_per_gpu`, `effective_batch_size` and `peak_gpu_memory_used_mib`, the peak `nvidia-smi`
reading of each GPU sampled every second, in its `measurements.json` ([README § Storage](../README.md#storage)). Size a
new batch against that peak, not LeRobot's `mem_gb`, which leaves out the CUDA context and the allocator's cache. It
also records `peak_container_memory_bytes`, the kernel's peak for the trainer container's RAM, `/dev/shm` and page cache
included, so an eval's spike counts; compare it with the job's `memory_mib` before raising `num_workers` or
`batch_size`. It is `null` where the container has no cgroup v2 `memory.peak`.

## Variants

GPU count is not part of the hardware a local preset targets: on a workstation with more GPUs, keep the preset for your
per-GPU memory and set the GPU count when you submit (the UI's GPUs field, or `resources.gpu_count`). With N GPUs the
effective batch grows N times and the learning rate stays as set, so the preset's schedule trains on N times the data;
divide `steps`, `save_freq` and `eval_steps` by N to train on the same data. The UI says so whenever the GPU count
differs from the preset's. Run `--smoke` first; [README § Multiple GPUs](../README.md#multiple-gpus) covers pinning the
GPUs and a first collective that hangs.

| Start from              | To run on                      | Change                                                                                      |
| ----------------------- | ------------------------------ | ------------------------------------------------------------------------------------------- |
| `gr00t-local-1gpu-96gb` | local 2× RTX PRO 6000          | GPUs 2 (effective 128); `steps` 10000, `save_freq` 2500, `eval_steps` 500 for the same data |
| `gr00t-aws-8gpu-96gb`   | AWS 4× H100 80 GB (`p5` queue) | queue, `gpu_count` 4, `batch_size` 64                                                       |

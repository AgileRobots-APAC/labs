import { describe, expect, it } from 'vitest'

import type { BackendInfo, CompactSubmitJob, DatasetEntry, JobSpec, Preset } from '@/api/training/schemas'

import {
  backendChoices,
  backendPreset,
  buildRequest,
  chooseDataset,
  copyDraft,
  copyNotice,
  datasetChoices,
  defaultOutput,
  defaultRuntimeSeconds,
  gpuCounts,
  gpuScalingHint,
  hyperparamsFromForm,
  instanceNote,
  memoryGib,
  memoryMibFromForm,
  moveToBackend,
  outputName,
  presetChoices,
  presetDraft,
  presetLabel,
  resourceSummary,
  templateBackend,
  withPreset,
} from './newJob'

const runtime = { default_seconds: 86400, maximum_seconds: 172800, smoke_maximum_seconds: 3600, caps_full_runs: true }
const local: BackendInfo = {
  name: 'local',
  image: 'labs-lerobot-train:local',
  output_root: 'local:',
  runtime: { ...runtime, caps_full_runs: false },
  progress_refresh_seconds: 5,
  resources: {
    defaults: { 1: { vcpu: 24, memory_mib: 100000 }, 2: { vcpu: 24, memory_mib: 100000 } },
    maximum: { vcpu: 24, memory_mib: 100000 },
  },
}
const batch: BackendInfo = {
  name: 'aws_batch',
  image: null,
  output_root: 's3:b/published/',
  runtime,
  progress_refresh_seconds: 30,
  resources: {
    defaults: {
      1: { vcpu: 16, memory_mib: 120000 },
      2: { vcpu: 23, memory_mib: 180000 },
      4: { vcpu: 46, memory_mib: 360000 },
      8: { vcpu: 92, memory_mib: 1100000 },
    },
  },
  queue: 'gpu-q',
}

const preset = {
  name: 'gr00t-local-1gpu-96gb',
  backend: 'local',
  gpu_memory_gb: 96,
  request: {
    recipe_id: 'gr00t',
    dataset: 'local:placeholder',
    output: 'placeholder',
    owner: 'ui',
    hyperparams: { steps: 1000 },
    resources: { gpu_count: 1, vcpu: 16, memory_mib: 65536 },
  },
} as unknown as Preset

const selection = {
  base: preset.request,
  dataset: 'local:pick',
  output: 'run-1',
  gpus: 2,
  runtimeHours: '',
  smoke: false,
  hyperparams: {},
}

describe('defaultOutput', () => {
  it('names the run after recipe, dataset leaf and UTC minute', () => {
    expect(defaultOutput('gr00t', 's3:bucket/datasets/pick-v1', new Date('2026-09-29T13:35:59Z'))).toBe(
      'gr00t-pick-v1-20260929-1335',
    )
  })
})

describe('buildRequest', () => {
  it('overrides the preset with what the operator chose', () => {
    expect(buildRequest(preset, { ...selection, hyperparams: { steps: 20 } })).toMatchObject({
      recipe_id: 'gr00t',
      dataset: 'local:pick',
      output: 'run-1',
      smoke: false,
      hyperparams: { steps: 20 },
      resources: { gpu_count: 2 },
      runtime_timeout_seconds: null,
    })
  })

  it("sends only the vCPU and memory the operator set, leaving the rest to the backend's defaults", () => {
    expect(buildRequest(preset, { ...selection, vcpu: 8 })?.resources).toEqual({ gpu_count: 2, vcpu: 8 })
    expect(buildRequest(preset, { ...selection, memoryMib: 200000 })?.resources).toEqual({
      gpu_count: 2,
      memory_mib: 200000,
    })
  })

  it('leaves unset resources to the service defaults', () => {
    const base = { ...preset.request, resources: undefined } as CompactSubmitJob

    expect(buildRequest(preset, { ...selection, base })?.resources).toEqual({ gpu_count: 2 })
  })

  it("submits as the form's owner, never a copied job's", () => {
    expect(buildRequest(preset, { ...selection, base: { ...preset.request, owner: 'alice' } })?.owner).toBe('ui')
  })

  it('converts a positive runtime cap in hours and drops anything else', () => {
    expect(buildRequest(preset, { ...selection, runtimeHours: '1.5' })?.runtime_timeout_seconds).toBe(5400)
    expect(buildRequest(preset, { ...selection, runtimeHours: '0' })?.runtime_timeout_seconds).toBeNull()
    expect(buildRequest(preset, { ...selection, runtimeHours: 'abc' })?.runtime_timeout_seconds).toBeNull()
  })

  it('sends no runtime cap to a backend that caps no full run', () => {
    expect(buildRequest(preset, { ...selection, runtimeHours: '1.5' }, false)?.runtime_timeout_seconds).toBeNull()
  })

  it('has nothing to send without a preset, dataset or output', () => {
    expect(buildRequest(undefined, selection)).toBeNull()
    expect(buildRequest(preset, { ...selection, dataset: '' })).toBeNull()
    expect(buildRequest(preset, { ...selection, output: '' })).toBeNull()
  })
})

describe('defaultRuntimeSeconds', () => {
  it('takes the full-run default, capped to the smoke maximum for a smoke', () => {
    expect(defaultRuntimeSeconds(false, runtime)).toBe(86400)
    expect(defaultRuntimeSeconds(true, runtime)).toBe(3600)
    expect(defaultRuntimeSeconds(true, { ...runtime, default_seconds: 1800 })).toBe(1800)
  })

  it('leaves a full run uncapped and caps a smoke at its maximum where full runs run uncapped', () => {
    expect(defaultRuntimeSeconds(false, local.runtime)).toBeNull()
    expect(defaultRuntimeSeconds(true, { ...local.runtime, default_seconds: 1800 })).toBe(3600)
  })

  it('is unknown until the backend loads', () => {
    expect(defaultRuntimeSeconds(true, undefined)).toBeUndefined()
  })
})

describe('hyperparamsFromForm', () => {
  const properties = {
    steps: { type: 'integer' },
    learning_rate: { anyOf: [{ type: 'number' }, { type: 'null' }] },
    tune_llm: { type: 'boolean' },
    note: { type: 'string' },
  }
  const form = (values: Record<string, string>) => (name: string) => values[name] ?? null

  it('reads each held field by its schema type', () => {
    const held = { steps: 1, learning_rate: 0.1, tune_llm: true, note: '' }

    expect(hyperparamsFromForm(held, form({ steps: '20', learning_rate: '1e-4', note: 'x' }), properties)).toEqual({
      steps: 20,
      learning_rate: 1e-4,
      tune_llm: false,
      note: 'x',
    })
  })

  it('sends a cleared number as null for the service to validate, never as 0', () => {
    expect(hyperparamsFromForm({ learning_rate: 0.1 }, form({ learning_rate: '' }), properties)).toEqual({
      learning_rate: null,
    })
  })
})

describe('backendChoices', () => {
  it('describes AWS Batch by its own queue whichever backend is selected', () => {
    const [, aws] = backendChoices([local, batch], true)

    expect(aws).toMatchObject({ value: 'aws_batch', detail: 'Queue gpu-q', disabledReason: undefined })
  })

  it('disables a backend the deployment lacks or the UI may not use', () => {
    expect(backendChoices([batch], true)[0].disabledReason).toBe('Not configured on this deployment')
    expect(backendChoices([local], true)[1].disabledReason).toBe(
      'Not configured: see "Train on AWS Batch" in the training README',
    )
    expect(backendChoices([local, batch], false)[1].disabledReason).toBe(
      'Off: set training.allow_cloud_submit in config_training.yml',
    )
  })
})

const awsPreset = {
  ...preset,
  name: 'gr00t-aws-1gpu-96gb',
  backend: 'aws_batch',
  recommended_instance: 'g7e.4xlarge',
} as unknown as Preset

describe('presetChoices', () => {
  it('names the GPUs a preset was sized for', () => {
    expect(presetChoices([preset])[0].detail).toBe('gr00t · 1× 96 GB GPU · batch ?')
  })

  it('names the instance an AWS preset was sized for', () => {
    expect(presetChoices([awsPreset])[0].detail).toBe('gr00t · 1× 96 GB GPU · batch ? · Sized for g7e.4xlarge')
  })
})

describe('instanceNote', () => {
  const draft = presetDraft(awsPreset)

  it('names the instance the preset is sized for', () => {
    expect(instanceNote(draft, awsPreset)).toBe('Sized for g7e.4xlarge; the queue picks the instance type.')
  })

  it.each([
    ['another GPU count', { ...draft, gpus: 2 }],
    ['a copied job', { ...draft, preset: undefined }],
  ])('names none for %s', (_, changed) => {
    expect(instanceNote(changed, awsPreset)).toBe('The queue picks the instance type.')
  })
})

describe('gpuScalingHint', () => {
  const draft = presetDraft(preset)

  it('stays quiet on the GPU count the draft is sized for', () => {
    expect(gpuScalingHint(draft)).toBeUndefined()
  })

  it('says how to keep the same data when the GPU count changes', () => {
    expect(gpuScalingHint({ ...draft, gpus: 2 })).toBe(
      'gr00t-local-1gpu-96gb is sized for 1 GPU, so each step now trains on 2× the samples and the learning rate is ' +
        'not rescaled. To train on the same data, multiply steps, save_freq and eval_steps by 0.5.',
    )
  })

  it('measures a copied job against the GPU count it ran on', () => {
    const copied = copyDraft('job-a', { ...preset.request, resources: { gpu_count: 2, vcpu: 16, memory_mib: 65536 } })

    expect(gpuScalingHint(copied)).toBeUndefined()
    expect(gpuScalingHint({ ...copied, gpus: 4 })).toMatch(/^The copied job ran on 2 GPU, .* by 0\.5\.$/)
  })
})

describe('datasets', () => {
  const digest = `sha256:${'d'.repeat(64)}`
  const manifested = { manifest_digest: digest, producer: 'dataset-builder' }
  const entries: DatasetEntry[] = [
    { uri: 'local:pick', backends: ['local'], episodes: 12, codebase_version: 'v3.0', ...manifested },
    { uri: 'local:old', backends: ['local'], problem: 'meta/info.json: missing' },
    { uri: 'local:hand-converted', backends: ['local'], episodes: 416, codebase_version: 'v3.0' },
    {
      uri: 's3:b/datasets/pick-v1',
      backends: ['local', 'aws_batch'],
      episodes: 40,
      codebase_version: 'v3.0',
      manifest_digest: digest,
      producer: 'dataset-import',
    },
  ]

  it('offers only datasets the backend can read and disables broken ones', () => {
    expect(datasetChoices(entries, 'aws_batch').map((choice) => choice.value)).toEqual(['s3:b/datasets/pick-v1'])
    expect(datasetChoices(entries, 'local')[1]).toMatchObject({
      value: 'local:old',
      disabledReason: 'meta/info.json: missing',
    })
  })

  it('disables a dataset without a manifest, naming the task that gives it one', () => {
    expect(datasetChoices(entries, 'local')[2]).toMatchObject({
      value: 'local:hand-converted',
      disabledReason: 'No manifest: give it one with task dataset-import',
    })
  })

  it('tells built datasets from imported ones and shows the pinning digest', () => {
    const [built, , , imported] = datasetChoices(entries, 'local')
    expect(built.detail).toBe('12 episodes · LeRobot v3.0 · built · sha256:dddddddddddd')
    expect(imported.detail).toBe('40 episodes · LeRobot v3.0 · imported · sha256:dddddddddddd')
  })

  it('keeps the chosen dataset while it stays trainable, else takes the first trainable one', () => {
    expect(chooseDataset(entries, 'local', 's3:b/datasets/pick-v1')).toBe('s3:b/datasets/pick-v1')
    expect(chooseDataset(entries, 'aws_batch', 'local:pick')).toBe('s3:b/datasets/pick-v1')
    expect(chooseDataset(entries, 'local', 'local:old')).toBe('local:pick')
    expect(chooseDataset(entries, 'local', 'local:hand-converted')).toBe('local:pick')
    expect(chooseDataset([], 'local', '')).toBe('')
  })
})

describe('presetDraft', () => {
  it("starts a smoke run from the preset's request", () => {
    expect(presetDraft(preset)).toEqual({
      base: preset.request,
      preset: 'gr00t-local-1gpu-96gb',
      output: '',
      gpus: 1,
      vcpu: 16,
      memoryMib: 65536,
      runtimeHours: '',
      smoke: true,
      hyperparams: { steps: 1000 },
    })
  })

  it('copies the hyperparameters, so editing the draft leaves the preset intact', () => {
    presetDraft(preset).hyperparams.steps = 5

    expect(preset.request.hyperparams).toEqual({ steps: 1000 })
  })
})

describe('outputName', () => {
  const now = new Date('2026-09-29T13:35:00Z')

  it('follows the dataset until the operator names it, and stays unnamed without a dataset', () => {
    expect(outputName(presetDraft(preset), 'local:pick', now)).toBe('gr00t-pick-20260929-1335')
    expect(outputName(presetDraft(preset), '', now)).toBe('')
    expect(outputName({ ...presetDraft(preset), output: 'mine' }, 'local:pick', now)).toBe('mine')
  })
})

describe('templateBackend', () => {
  const job = (backend: string) => ({ backend }) as unknown as JobSpec

  it("keeps the job's backend only where this UI may submit to it", () => {
    expect(templateBackend(job('aws_batch'), [local, batch], true)).toBe('aws_batch')
    expect(templateBackend(job('aws_batch'), [local, batch], false)).toBeUndefined()
    expect(templateBackend(job('aws_batch'), [local], true)).toBeUndefined()
  })
})

describe('copyDraft', () => {
  // As the service stores a smoke: its request, before the caps
  const request = {
    recipe_id: 'gr00t',
    dataset: 'local:pick@sha256:abc',
    base_checkpoint: 'local:gr00t-pick-finetune',
    output: 'gr00t-pick-20261015-0900',
    owner: 'alice',
    hyperparams: { steps: 20000, learning_rate: 0.0002, batch_size: 64 },
    resources: { gpu_count: 2, vcpu: 16, memory_mib: 65536 },
    runtime_timeout_seconds: 5400,
    smoke: true,
    allow_contract_mismatch: false,
    tracking: { project: 'pick' },
    split: { eval_fraction: 0.1, seed: 7 },
  } as unknown as CompactSubmitJob

  it('starts from the request as submitted, under a new output name', () => {
    expect(copyDraft('job-a', request)).toEqual({
      base: request,
      copiedFrom: 'job-a',
      output: '',
      gpus: 2,
      vcpu: 16,
      memoryMib: 65536,
      runtimeHours: '1.5',
      smoke: true,
      hyperparams: request.hyperparams,
    })
  })

  it("turns a smoke into a full run of the operator's values by its flag alone", () => {
    const draft = copyDraft('job-a', request)

    expect(buildRequest(preset, { ...draft, smoke: false, dataset: 'local:pick', output: 'run-2' })).toEqual({
      ...request,
      owner: 'ui',
      dataset: 'local:pick',
      output: 'run-2',
      smoke: false,
    })
  })

  describe('withPreset', () => {
    const small = {
      ...preset,
      name: 'gr00t-local-1gpu-32gb',
      request: { ...preset.request, hyperparams: { batch_size: 8 }, resources: { gpu_count: 1, vcpu: 8 } },
    } as unknown as Preset

    it("takes another station's resources and hyperparameters and keeps the job's other choices", () => {
      const moved = withPreset(copyDraft('job-a', request), small)

      expect(moved).toMatchObject({ preset: 'gr00t-local-1gpu-32gb', copiedFrom: 'job-a', gpus: 1, smoke: true })
      expect(buildRequest(small, { ...moved, dataset: 'local:pick', output: 'run-2' })).toEqual({
        ...request,
        owner: 'ui',
        dataset: 'local:pick',
        output: 'run-2',
        hyperparams: { batch_size: 8 },
        resources: { gpu_count: 1, vcpu: 8 },
      })
    })

    it('starts over from a preset of another recipe', () => {
      const pi05 = { ...preset, name: 'pi05-local-1gpu-96gb', request: { ...preset.request, recipe_id: 'pi05' } }

      expect(withPreset(copyDraft('job-a', request), pi05)).toEqual(presetDraft(pi05))
    })
  })

  describe('moveToBackend', () => {
    const pinned = copyDraft('job-a', { ...request, image_digest: 'labs-training:dev' })
    const aws = { ...preset, name: 'gr00t-aws-1gpu-48gb', backend: 'aws_batch' } as Preset

    it('keeps a copied job as submitted when its own backend is picked again', () => {
      expect(moveToBackend(pinned, [preset, aws], 'local', 'local')).toBe(pinned)
    })

    it("takes the new backend's preset and leaves the job's trainer image behind", () => {
      const moved = moveToBackend(pinned, [preset, aws], 'local', 'aws_batch')

      expect(moved).toMatchObject({ preset: 'gr00t-aws-1gpu-48gb', copiedFrom: 'job-a' })
      expect(moved.base.image_digest).toBeNull()
    })
  })

  describe('copyNotice', () => {
    it('says what the copy holds, and that a pinned trainer image comes with it', () => {
      const draft = copyDraft('job-a', request)
      const pinned = copyDraft('job-a', { ...request, image_digest: 'labs-training:dev' })

      expect(copyNotice('job-a', draft)).toBe('Copied from job job-a as submitted, under a new output name.')
      expect(copyNotice('job-a', withPreset(pinned, preset))).toBe(
        'Copied from job job-a, with the resources and hyperparameters of preset gr00t-local-1gpu-96gb. ' +
          'It runs on the pinned image labs-training:dev, not the current one.',
      )
    })

    it('says nothing is copied once the form starts over', () => {
      expect(copyNotice('job-a', presetDraft(preset))).toBe(
        'Started over from preset gr00t-local-1gpu-96gb, so nothing is copied from job job-a any more.',
      )
    })
  })

  describe('presetLabel', () => {
    it('names the preset, or the job a copy holds', () => {
      expect(presetLabel(presetDraft(preset), preset)).toBe('gr00t-local-1gpu-96gb')
      expect(presetLabel(copyDraft('job-a', request), preset)).toBe('As job job-a')
    })

    it('says the backend has no preset, since nothing can be submitted without one', () => {
      expect(presetLabel(copyDraft('job-a', request), undefined)).toBe('No preset for this backend')
      expect(presetLabel(presetDraft(preset), undefined)).toBe('No preset for this backend')
    })
  })
})

describe('backendPreset', () => {
  const pi05 = { ...preset, name: 'pi05-aws-1gpu-48gb', backend: 'aws_batch', request: { recipe_id: 'pi05' } }
  const gr00t = { ...preset, name: 'gr00t-aws-1gpu-48gb', backend: 'aws_batch' }

  it("prefers the backend's preset of the same recipe, then its first", () => {
    expect(backendPreset([preset, pi05, gr00t] as Preset[], 'aws_batch', 'gr00t')).toBe(gr00t)
    expect(backendPreset([preset, pi05] as Preset[], 'aws_batch', 'gr00t')).toBe(pi05)
    expect(backendPreset([preset], 'aws_batch', 'gr00t')).toBeUndefined()
  })
})

describe('resources', () => {
  it('offers the GPU counts the backend has defaults for, in order', () => {
    expect(gpuCounts(batch)).toEqual([1, 2, 4, 8])
    expect(gpuCounts(undefined)).toEqual([])
  })

  it("shows the operator's values over the backend's defaults for the GPU count", () => {
    const draft = { ...presetDraft(preset), gpus: 4, vcpu: undefined, memoryMib: undefined }

    expect(resourceSummary(draft, batch)).toBe('4 GPU · 46 vCPU · 351.563 GiB')
    expect(resourceSummary({ ...draft, vcpu: 30 }, batch)).toBe('4 GPU · 30 vCPU · 351.563 GiB')
    expect(resourceSummary({ ...draft, gpus: 3 }, batch)).toBe('3 GPU · not offered by this backend')
  })

  it('keeps an untouched memory exact and reads a typed one as GiB', () => {
    expect(memoryMibFromForm(memoryGib(120000), 120000)).toBe(120000)
    expect(memoryMibFromForm('100', 120000)).toBe(102400)
    expect(memoryMibFromForm(' ', 120000)).toBeUndefined()
  })
})

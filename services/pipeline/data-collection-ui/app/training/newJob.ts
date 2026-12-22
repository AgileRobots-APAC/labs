import type { BackendInfo, CompactSubmitJob, DatasetEntry, JobSpec, Preset } from '@/api/training/schemas'
import { shortDigest } from '@/artifacts/refs'

import type { Backend } from './submission'

export type Choice = { value: string; title: string; detail: string; disabledReason?: string }
export type JsonSchema = {
  type?: string
  anyOf?: JsonSchema[]
  minimum?: number
  maximum?: number
  exclusiveMinimum?: number
}
export type Draft = {
  // The request the form edits: its preset's, or a copied job's as submitted
  base: CompactSubmitJob
  // The preset whose resources and hyperparameters it holds; none while they are the copied job's
  preset?: string
  copiedFrom?: string
  // Empty takes the default name, which follows the dataset
  output: string
  gpus: number
  // Unset takes the backend's default for the GPU count
  vcpu?: number
  memoryMib?: number
  runtimeHours: string
  smoke: boolean
  hyperparams: Record<string, unknown>
}
export type Selection = Draft & { dataset: string }

const BACKENDS: readonly Backend[] = ['local', 'aws_batch']

export function defaultOutput(recipeId: string, datasetUri: string, now: Date): string {
  const name = datasetUri.split(/[:/]/).at(-1) ?? datasetUri
  const stamp = now.toISOString().slice(0, 16).replace(/[-:]/g, '').replace('T', '-')
  return `${recipeId}-${name}-${stamp}`
}

// Unnamed until a dataset is chosen
export const outputName = (draft: Draft, dataset: string, now: Date) =>
  draft.output || (dataset ? defaultOutput(draft.base.recipe_id, dataset, now) : '')

export function presetDraft(preset: Preset): Draft {
  return {
    base: preset.request,
    preset: preset.name,
    output: '',
    ...requestedResources(preset.request),
    runtimeHours: '',
    smoke: true,
    hyperparams: { ...preset.request.hyperparams },
  }
}

const ratio = (value: number) => Number(value.toFixed(3))

const requestedResources = (request: CompactSubmitJob) => ({
  gpus: request.resources?.gpu_count ?? 1,
  vcpu: request.resources?.vcpu ?? undefined,
  memoryMib: request.resources?.memory_mib ?? undefined,
})

// The service stores the request before its smoke caps, so a copied smoke becomes a full run by its flag alone
export function copyDraft(jobId: string, request: CompactSubmitJob): Draft {
  const seconds = request.runtime_timeout_seconds
  return {
    base: request,
    copiedFrom: jobId,
    output: '',
    ...requestedResources(request),
    runtimeHours: seconds ? String(ratio(seconds / 3600)) : '',
    smoke: request.smoke,
    hyperparams: { ...request.hyperparams },
  }
}

// A preset sizes its schedule with its batch, so its hyperparameters replace the draft's; another recipe starts over
export function withPreset(draft: Draft, preset: Preset): Draft {
  if (preset.request.recipe_id !== draft.base.recipe_id) return presetDraft(preset)
  return {
    ...draft,
    base: { ...draft.base, resources: preset.request.resources },
    preset: preset.name,
    ...requestedResources(preset.request),
    hyperparams: { ...preset.request.hyperparams },
  }
}

// The same recipe's preset where the backend has one
export function backendPreset(presets: readonly Preset[], backend: string, recipeId: string): Preset | undefined {
  const choices = presets.filter((preset) => preset.backend === backend)
  return choices.find((preset) => preset.request.recipe_id === recipeId) ?? choices[0]
}

// A trainer image lives in one backend's registry, so a copied job's pinned image stays behind
export function moveToBackend(draft: Draft, presets: readonly Preset[], from: string, to: string): Draft {
  const next = backendPreset(presets, to, draft.base.recipe_id)
  if (from === to || !next) return draft
  const moved = withPreset(draft, next)
  return { ...moved, base: { ...moved.base, image_digest: null } }
}

// The owner comes from a preset, so without one for the backend nothing can be submitted
export function presetLabel(draft: Draft, preset: Preset | undefined): string {
  if (!preset) return 'No preset for this backend'
  return draft.preset ?? `As job ${draft.copiedFrom}`
}

export function copyNotice(jobId: string, draft: Draft): string {
  if (!draft.copiedFrom)
    return `Started over from preset ${draft.preset}, so nothing is copied from job ${jobId} any more.`
  const copied = draft.preset
    ? `Copied from job ${jobId}, with the resources and hyperparameters of preset ${draft.preset}.`
    : `Copied from job ${jobId} as submitted, under a new output name.`
  const image = draft.base.image_digest
  return image ? `${copied} It runs on the pinned image ${image}, not the current one.` : copied
}

// The job's backend, unless this deployment lacks it or the UI may not submit to it
export function templateBackend(
  spec: JobSpec,
  backends: readonly BackendInfo[],
  allowCloudSubmit: boolean,
): string | undefined {
  const choice = backendChoices(backends, allowCloudSubmit).find((item) => item.value === spec.backend)
  return choice && !choice.disabledReason ? choice.value : undefined
}

// A schedule assumes the GPU count it was sized for; another count changes the samples each step trains on
export function gpuScalingHint(draft: Draft): string | undefined {
  const sizedFor = draft.base.resources?.gpu_count ?? 1
  if (draft.gpus === sizedFor) return undefined
  const source = draft.preset ? `${draft.preset} is sized for` : 'The copied job ran on'
  return (
    `${source} ${sizedFor} GPU, so each step now trains on ${ratio(draft.gpus / sizedFor)}× the samples ` +
    `and the learning rate is not rescaled. To train on the same data, multiply steps, save_freq and eval_steps by ` +
    `${ratio(sizedFor / draft.gpus)}.`
  )
}

export function gpuCounts(info: BackendInfo | undefined): number[] {
  return Object.keys(info?.resources.defaults ?? {})
    .map(Number)
    .sort((a, b) => a - b)
}

export const memoryGib = (mib: number) => String(ratio(mib / 1024))

// An untouched field keeps the exact MiB, which GiB with three decimals cannot round-trip
export function memoryMibFromForm(raw: string, held: number | undefined): number | undefined {
  const value = raw.trim()
  if (!value) return undefined
  if (held !== undefined && value === memoryGib(held)) return held
  return Math.round(Number(value) * 1024)
}

export function resourceSummary(draft: Draft, info: BackendInfo | undefined): string {
  const fallback = info?.resources.defaults[String(draft.gpus)]
  if (!fallback) return `${draft.gpus} GPU · not offered by this backend`
  const vcpu = draft.vcpu ?? fallback.vcpu
  const memoryMib = draft.memoryMib ?? fallback.memory_mib
  return `${draft.gpus} GPU · ${vcpu} vCPU · ${memoryGib(memoryMib)} GiB`
}

// The cap a job gets without a typed one: null runs uncapped, undefined is unknown until the backend loads
export function defaultRuntimeSeconds(smoke: boolean, runtime: BackendInfo['runtime'] | undefined) {
  if (!runtime) return undefined
  if (!runtime.caps_full_runs) return smoke ? runtime.smoke_maximum_seconds : null
  return smoke ? Math.min(runtime.default_seconds, runtime.smoke_maximum_seconds) : runtime.default_seconds
}

// The owner is always the form's, never a copied job's; a backend that caps no full run refuses any cap
export function buildRequest(
  preset: Preset | undefined,
  selection: Selection,
  capsFullRuns = true,
): CompactSubmitJob | null {
  if (!preset || !selection.dataset || !selection.output) return null
  const hours = capsFullRuns ? Number.parseFloat(selection.runtimeHours) : Number.NaN
  return {
    ...selection.base,
    owner: preset.request.owner,
    dataset: selection.dataset,
    output: selection.output,
    smoke: selection.smoke,
    hyperparams: selection.hyperparams,
    resources: {
      gpu_count: selection.gpus,
      ...(selection.vcpu !== undefined && { vcpu: selection.vcpu }),
      ...(selection.memoryMib !== undefined && { memory_mib: selection.memoryMib }),
    },
    runtime_timeout_seconds: Number.isFinite(hours) && hours > 0 ? Math.round(hours * 3600) : null,
  } as CompactSubmitJob
}

export function schemaType(schema: JsonSchema | undefined): string {
  return schema?.type ?? schema?.anyOf?.find((option) => option.type !== 'null')?.type ?? 'string'
}

export function hyperparamsFromForm(
  held: Record<string, unknown>,
  read: (name: string) => FormDataEntryValue | null,
  properties: Record<string, JsonSchema> | undefined,
): Record<string, unknown> {
  return Object.fromEntries(
    Object.keys(held).map((name) => {
      const type = schemaType(properties?.[name])
      if (type === 'boolean') return [name, read(name) === 'on']
      const raw = String(read(name) ?? '').trim()
      if (type !== 'integer' && type !== 'number') return [name, raw]
      return [name, raw === '' ? null : Number(raw)]
    }),
  )
}

export function backendChoices(backends: readonly BackendInfo[], allowCloudSubmit: boolean): Choice[] {
  return BACKENDS.map((name) => {
    const info = backends.find((backend) => backend.name === name)
    const disabledReason =
      name === 'aws_batch'
        ? !info
          ? 'Not configured: see "Train on AWS Batch" in the training README'
          : !allowCloudSubmit
            ? 'Off: set training.allow_cloud_submit in config_training.yml'
            : undefined
        : !info
          ? 'Not configured on this deployment'
          : undefined
    return {
      value: name,
      title: name === 'local' ? 'This station' : 'AWS Batch',
      detail: name === 'local' ? 'Runs on this workstation through Docker' : `Queue ${info?.queue ?? '?'}`,
      disabledReason,
    }
  })
}

export function presetChoices(presets: readonly Preset[]): Choice[] {
  return presets.map(({ name, gpu_memory_gb, recommended_instance, request }) => ({
    value: name,
    title: name,
    detail:
      `${request.recipe_id} · ${request.resources?.gpu_count ?? 1}× ${gpu_memory_gb} GB GPU · batch ${String(request.hyperparams?.batch_size ?? '?')}` +
      (recommended_instance ? ` · Sized for ${recommended_instance}` : ''),
  }))
}

// The instance fits the preset's own shape only, so a copied job or another GPU count names none
export function instanceNote(draft: Draft, preset: Preset | undefined): string {
  const instance = draft.preset === preset?.name ? preset?.recommended_instance : undefined
  const sizedFor = preset?.request.resources?.gpu_count ?? 1
  if (!instance || draft.gpus !== sizedFor) return 'The queue picks the instance type.'
  return `Sized for ${instance}; the queue picks the instance type.`
}

const readableBy = (entries: readonly DatasetEntry[], backend: string) =>
  entries.filter((entry) => entry.backends.includes(backend))

// Training refuses a dataset without a manifest, so it is listed but not offered
const unusableReason = (entry: DatasetEntry) =>
  entry.problem ?? (entry.manifest_digest ? undefined : 'No manifest: give it one with task dataset-import')

const PRODUCER_LABEL: Record<string, string> = { 'dataset-builder': 'built', 'dataset-import': 'imported' }

export function datasetChoices(entries: readonly DatasetEntry[], backend: string): Choice[] {
  return readableBy(entries, backend).map((entry) => {
    const facts = [`${entry.episodes ?? '?'} episodes`, `LeRobot ${entry.codebase_version ?? '?'}`]
    if (entry.manifest_digest) {
      const producer = entry.producer ?? 'unknown producer'
      facts.push(PRODUCER_LABEL[producer] ?? producer, shortDigest(entry.manifest_digest))
    }
    return { value: entry.uri, title: entry.uri, detail: facts.join(' · '), disabledReason: unusableReason(entry) }
  })
}

export function chooseDataset(entries: readonly DatasetEntry[], backend: string, chosen: string): string {
  const trainable = readableBy(entries, backend).filter((entry) => !unusableReason(entry))
  return trainable.some((entry) => entry.uri === chosen) ? chosen : (trainable[0]?.uri ?? '')
}

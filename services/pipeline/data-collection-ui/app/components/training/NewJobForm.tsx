import { Eye, Play, RotateCcw } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { type SubmitTarget, useFetcher, useNavigate } from 'react-router'

import type {
  BackendInfo,
  CompactSubmitJob,
  DryRunResult,
  JobSpec,
  Preset,
  RecipeInfo,
  StockModelStatus,
} from '@/api/training/schemas'
import Alert from '@/components/Alert'
import Button from '@/components/Button'
import Container from '@/components/Container'
import Separator from '@/components/Container/Separator'
import ContainerTitle from '@/components/Container/Title'
import TeleoperationButton from '@/components/TeleoperationActions/TeleoperationButton'
import { useToast } from '@/components/Toasts'
import {
  backendChoices,
  backendPreset,
  buildRequest,
  chooseDataset,
  copyDraft,
  copyNotice,
  datasetChoices,
  defaultRuntimeSeconds,
  type Draft,
  gpuCounts,
  gpuScalingHint,
  hyperparamsFromForm,
  instanceNote,
  type JsonSchema,
  memoryGib,
  memoryMibFromForm,
  moveToBackend,
  outputName,
  presetChoices,
  presetDraft,
  presetLabel,
  resourceSummary,
  schemaType,
  templateBackend,
  withPreset,
} from '@/training/newJob'
import useOnFetcherSuccess from '@/utils/useOnFetcherSuccess'

import ChoiceDialog from './ChoiceDialog'
import Detail from './Detail'
import { backendLabel, effectiveBatch, hoursLabel, splitSummary } from './format'
import FormDialog from './FormDialog'
import useDatasetCatalog from './useDatasetCatalog'

type NewJobFormProps = {
  recipes: RecipeInfo[]
  presets: Preset[]
  backends: BackendInfo[]
  models: StockModelStatus[]
  allowCloudSubmit: boolean
  // A job to copy; a null request means it could not be loaded or predates copying
  template?: { jobId: string; spec: JobSpec | null; request: CompactSubmitJob | null }
}

type SubmitResult = { blockers: string[]; warnings?: string[]; error?: string; preview?: DryRunResult; jobId?: string }

// The Instruction dialog's field style, the app's only other free-text input
const FIELD = 'keyboard-focus bg-pastel-grey-100 text w-full rounded-sm p-4'
const ACTION = 'action keyboard-focus disabled:text-adriatic-200 w-fit shrink-0 cursor-pointer rounded-sm px-2 py-1'
const EMPTY_DRAFT: Draft = {
  base: { recipe_id: '', dataset: '', output: '', owner: '', smoke: true, allow_contract_mismatch: false },
  output: '',
  gpus: 1,
  runtimeHours: '',
  smoke: true,
  hyperparams: {},
}

function Row({ label, value, action }: { label: string; value: string; action?: React.ReactNode }) {
  return (
    <>
      <Separator />
      <div className='fullbleed padding flex flex-row items-center justify-between gap-3'>
        <span className='text text-franka-blue-200 w-40 shrink-0'>{label}</span>
        <span className='text min-w-0 flex-1 truncate' title={value}>
          {value}
        </span>
        {action}
      </div>
    </>
  )
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className='flex flex-col gap-1'>
      <span className='text text-franka-blue-200'>{label}</span>
      {children}
    </label>
  )
}

function StageModel({ model }: { model: StockModelStatus }) {
  const fetcher = useFetcher<{ message?: string }>()
  const toast = useToast()
  useOnFetcherSuccess(fetcher, () => {
    if (fetcher.data?.message) toast.show(fetcher.data.message, { variant: 'error' })
  })
  const staged = model.state === 'READY'
  const state = staged ? 'staged' : model.state.toLowerCase()
  return (
    <Row
      label='Base model'
      value={`${model.repo_id} — ${state}${model.message ? ` (${model.message})` : ''}`}
      action={
        !staged && (
          <fetcher.Form method='post' action='/api/training/model'>
            <input type='hidden' name='recipe_id' value={model.recipe_id} />
            <button className={ACTION} disabled={model.state === 'STAGING' || fetcher.state !== 'idle'}>
              Stage base model
            </button>
          </fetcher.Form>
        )
      }
    />
  )
}

export default function NewJobForm({
  recipes,
  presets,
  backends,
  models,
  allowCloudSubmit,
  template,
}: NewJobFormProps) {
  const spec = template?.spec
  const copiedBackend = spec ? templateBackend(spec, backends, allowCloudSubmit) : undefined
  const copying = Boolean(template?.request && copiedBackend)
  const copiedDataset = copying && spec ? spec.dataset.uri : ''
  const [backend, setBackend] = useState(copiedBackend ?? backends[0]?.name ?? 'local')
  const backendInfo = backends.find((item) => item.name === backend)
  const choices = presets.filter((preset) => preset.backend === backend)
  const [draft, setDraft] = useState(() =>
    copying && template?.request
      ? copyDraft(template.jobId, template.request)
      : choices[0]
        ? presetDraft(choices[0])
        : EMPTY_DRAFT,
  )
  // A copy holds no preset until one is picked, so the backend's for its recipe supplies the owner and reset
  const preset =
    choices.find((item) => item.name === draft.preset) ?? backendPreset(presets, backend, draft.base.recipe_id)
  const reset = () => setDraft(preset ? presetDraft(preset) : EMPTY_DRAFT)
  const { catalog: datasets, listed, listing, refresh } = useDatasetCatalog()
  const [chosenDataset, setDataset] = useState(copiedDataset)
  const dataset = chooseDataset(datasets.datasets, backend, chosenDataset)
  const datasetGone = copying && listed && chooseDataset(datasets.datasets, backend, copiedDataset) !== copiedDataset
  const recipe = recipes.find((item) => item.recipe_id === draft.base.recipe_id)
  const [created] = useState(() => new Date())
  const output = outputName(draft, dataset, created)

  const changeBackend = (name: string) => {
    setBackend(name)
    setDraft((held) => moveToBackend(held, presets, backend, name))
  }

  const properties = (recipe?.hyperparameters as { properties?: Record<string, JsonSchema> } | undefined)?.properties
  const model = backend === 'local' ? models.find((item) => item.recipe_id === recipe?.recipe_id) : undefined

  const capsFullRuns = backendInfo?.runtime.caps_full_runs ?? true
  const request = useMemo(
    () => buildRequest(preset, { ...draft, dataset, output }, capsFullRuns),
    [preset, draft, dataset, output, capsFullRuns],
  )
  const requestKey = JSON.stringify([backend, request])

  const fetcher = useFetcher<SubmitResult>()
  const [previewKey, setPreviewKey] = useState<string | null>(null)
  const navigate = useNavigate()
  const backendDialog = useRef<HTMLDialogElement>(null)
  const presetDialog = useRef<HTMLDialogElement>(null)
  const datasetDialog = useRef<HTMLDialogElement>(null)
  const settingsDialog = useRef<HTMLDialogElement>(null)
  const hyperparamsDialog = useRef<HTMLDialogElement>(null)
  const confirmDialog = useRef<HTMLDialogElement>(null)
  const result = fetcher.data
  const busy = fetcher.state !== 'idle'
  const previewCurrent = previewKey === requestKey && result?.preview !== undefined
  const canSubmit = previewCurrent && !result?.error && (result?.blockers.length ?? 0) === 0

  useEffect(() => {
    if (fetcher.state === 'idle' && result?.jobId) void navigate(`/training/jobs/${result.jobId}`)
  }, [fetcher.state, result, navigate])

  const send = (intent: 'preview' | 'submit', confirmedCloudSpend = false) => {
    if (!request) return
    if (intent === 'preview') setPreviewKey(requestKey)
    void fetcher.submit(
      // Plain JSON: the optional fields of the generated types are all serialisable
      { intent, backend, request, confirmedCloudSpend } as unknown as SubmitTarget,
      { method: 'post', action: '/api/training/submit', encType: 'application/json' },
    )
  }

  const preview = previewCurrent ? result?.preview : undefined
  // The confirmation shows the resolved spec, which carries the service's resource defaults
  const previewGpus = preview?.spec.resources?.gpu_count ?? 1
  const defaultHours = hoursLabel(defaultRuntimeSeconds(draft.smoke, backendInfo?.runtime))
  const runtime = !capsFullRuns
    ? defaultHours
    : draft.runtimeHours
      ? `${draft.runtimeHours} h`
      : `${defaultHours} (default)`
  const scalingHint = gpuScalingHint(draft)
  const maximum = backendInfo?.resources.maximum
  const fallback = backendInfo?.resources.defaults[String(draft.gpus)]

  return (
    <div className='screen:gap-5 flex flex-col gap-3'>
      <Container spacing='compact' title='New training job'>
        {template && (
          <Alert>
            {!template.request
              ? `Job ${template.jobId} could not be loaded or predates copying, so the form starts from the first preset.`
              : !copiedBackend
                ? `Job ${template.jobId} ran on ${backendLabel(spec?.backend ?? '')}, which this UI cannot submit to, so the form starts from the first preset.`
                : copyNotice(template.jobId, draft)}
          </Alert>
        )}
        {datasetGone && (
          <Alert>{`Job ${template?.jobId} trained on ${copiedDataset}, which ${backendLabel(backend)} cannot train on now. Pick a dataset.`}</Alert>
        )}
        <Row
          label='Where'
          value={backendLabel(backend)}
          action={
            <button className={ACTION} onClick={() => backendDialog.current?.showModal()}>
              Change
            </button>
          }
        />
        <Row
          label='Preset'
          value={presetLabel(draft, preset)}
          action={
            <button
              className={ACTION}
              disabled={choices.length < (draft.preset ? 2 : 1)}
              onClick={() => presetDialog.current?.showModal()}
            >
              Change preset
            </button>
          }
        />
        <Row
          label='Dataset'
          value={dataset || (listed ? 'No trainable dataset found' : 'Listing datasets…')}
          action={
            <>
              <button className={ACTION} disabled={listing} onClick={refresh}>
                Refresh list
              </button>
              <button className={ACTION} onClick={() => datasetDialog.current?.showModal()}>
                Change dataset
              </button>
            </>
          }
        />
        {model && <StageModel model={model} />}
        <Row
          label='Run'
          value={draft.smoke ? 'Smoke run: 100 steps, two episodes per task' : 'Full run'}
          action={
            <button className={ACTION} onClick={() => setDraft((held) => ({ ...held, smoke: !held.smoke }))}>
              {draft.smoke ? 'Switch to full run' : 'Switch to smoke run'}
            </button>
          }
        />
        <Row
          label='Output'
          value={`${backendInfo?.output_root ?? ''}${output}`}
          action={
            <button className={ACTION} onClick={() => settingsDialog.current?.showModal()}>
              Change settings
            </button>
          }
        />
        <Row
          label='Resources'
          value={`${resourceSummary(draft, backendInfo)} · effective batch ${effectiveBatch({ ...recipe?.defaults, ...draft.hyperparams }, draft.gpus)} · runtime cap ${runtime}`}
        />
        {scalingHint && <span className='text text-franka-blue-200'>{scalingHint}</span>}
        {datasets.unavailable.length > 0 && <Separator />}
        {datasets.unavailable.map((source) => (
          <Alert key={source}>{source}</Alert>
        ))}
      </Container>

      <Container spacing='compact'>
        <div className='flex flex-row items-center justify-between'>
          <ContainerTitle>Hyperparameters</ContainerTitle>
          <button className={ACTION} onClick={() => hyperparamsDialog.current?.showModal()}>
            Change hyperparameters
          </button>
        </div>
        <div className='grid w-full grid-flow-row grid-cols-5 gap-y-3'>
          {Object.entries(draft.hyperparams).map(([name, value]) => (
            <Detail key={name} label={name} value={String(value)} />
          ))}
        </div>
        <span className='text text-franka-blue-200'>Every other value keeps the recipe default.</span>
      </Container>

      <Container spacing='compact' title='Preview'>
        {!preview && !result?.error && (
          <Alert>Preview checks the job against the dataset and the station. Submit once it is clean.</Alert>
        )}
        {preview && (
          <div className='grid w-full grid-flow-row grid-cols-4 gap-y-3'>
            <Detail label='Output' value={preview.spec.output.uri} />
            <Detail label='Steps' value={String((preview.spec.hyperparams as Record<string, unknown>).steps ?? '?')} />
            <Detail
              label='Effective batch'
              value={effectiveBatch(preview.spec.hyperparams as Record<string, unknown>, previewGpus)}
            />
            <Detail label='Runtime cap' value={hoursLabel(preview.spec.runtime_timeout_seconds)} />
            {preview.spec.split && <Detail label='Episodes' value={splitSummary(preview.spec.split)} />}
            <Detail label='Image' value={preview.spec.image_digest} />
          </div>
        )}
        {result?.blockers.map((blocker) => (
          <Alert key={blocker} severity='error'>
            {blocker}
          </Alert>
        ))}
        {result?.warnings?.map((warning) => (
          <Alert key={warning} severity='warning'>
            {warning}
          </Alert>
        ))}
        {result?.error && <Alert severity='error'>{result.error}</Alert>}
        {preview && (
          <details>
            <summary className='text cursor-pointer'>lerobot command</summary>
            <pre className='text mt-1 font-mono text-xs whitespace-pre-wrap'>{preview.rendered_argv.join(' ')}</pre>
          </details>
        )}
      </Container>

      <Container className='shrink-0' spacing='compact' title='Controls'>
        <div className='flex w-full shrink-0 flex-row gap-9'>
          <TeleoperationButton
            ref={null}
            placement='left'
            label='Preview'
            Icon={Eye}
            type={request && !previewCurrent ? 'primary' : 'default'}
            disabled={!request || busy}
            onClick={() => send('preview')}
          />
          <TeleoperationButton
            ref={null}
            placement='middle'
            label={draft.smoke ? 'Submit smoke run' : 'Submit full run'}
            Icon={Play}
            type={canSubmit ? 'primary' : 'default'}
            disabled={!canSubmit || busy}
            onClick={() => (backend === 'local' ? send('submit') : confirmDialog.current?.showModal())}
          />
          <TeleoperationButton
            ref={null}
            placement='right'
            label='Reset to preset'
            Icon={RotateCcw}
            type='default'
            disabled={!preset || busy}
            onClick={reset}
          />
        </div>
      </Container>

      <ChoiceDialog
        title='Change where it runs'
        dialogRef={backendDialog}
        choices={backendChoices(backends, allowCloudSubmit)}
        selected={backend}
        onSelect={changeBackend}
      />
      <ChoiceDialog
        title='Change preset'
        dialogRef={presetDialog}
        choices={presetChoices(choices)}
        selected={draft.preset ?? ''}
        onSelect={(name) => {
          const picked = choices.find((item) => item.name === name)
          if (picked) setDraft((held) => withPreset(held, picked))
        }}
      />
      <ChoiceDialog
        title='Change dataset'
        dialogRef={datasetDialog}
        choices={datasetChoices(datasets.datasets, backend)}
        selected={dataset}
        onSelect={setDataset}
      />
      <FormDialog
        title='Change settings'
        dialogRef={settingsDialog}
        onSubmit={(form) =>
          setDraft((held) => {
            const named = String(form.get('output') ?? '').trim()
            return {
              ...held,
              // An unchanged default name stays unpinned, so it keeps following the dataset
              output: named === output ? held.output : named,
              gpus: Number(form.get('gpus') ?? 1),
              vcpu: String(form.get('vcpu') ?? '').trim() ? Number(form.get('vcpu')) : undefined,
              memoryMib: memoryMibFromForm(String(form.get('memoryGib') ?? ''), held.memoryMib),
              // Kept while the backend hides the field, for a switch back to one that caps full runs
              runtimeHours: form.has('runtimeHours') ? String(form.get('runtimeHours')) : held.runtimeHours,
            }
          })
        }
      >
        <Field label={`Output name, published under ${backendInfo?.output_root ?? ''}`}>
          <input key={output} name='output' defaultValue={output} className={FIELD} />
        </Field>
        <Field label='GPUs'>
          <select key={`gpus-${draft.gpus}`} name='gpus' defaultValue={draft.gpus} className={FIELD}>
            {[...new Set([...gpuCounts(backendInfo), draft.gpus])].map((count) => (
              <option key={count} value={count}>
                {count}
              </option>
            ))}
          </select>
        </Field>
        <Field label={`vCPUs, blank for the GPU count's default${maximum ? `, at most ${maximum.vcpu}` : ''}`}>
          <input
            key={`vcpu-${draft.vcpu ?? ''}`}
            name='vcpu'
            type='number'
            min={1}
            max={maximum?.vcpu}
            placeholder={fallback ? `${fallback.vcpu} for ${draft.gpus} GPU` : undefined}
            defaultValue={draft.vcpu ?? ''}
            className={FIELD}
          />
        </Field>
        <Field
          label={`Memory in GiB, blank for the GPU count's default${maximum ? `, at most ${memoryGib(maximum.memory_mib)}` : ''}`}
        >
          <input
            key={`memory-${draft.memoryMib ?? ''}`}
            name='memoryGib'
            type='number'
            min={1}
            step='any'
            max={maximum ? maximum.memory_mib / 1024 : undefined}
            placeholder={fallback ? `${memoryGib(fallback.memory_mib)} for ${draft.gpus} GPU` : undefined}
            defaultValue={draft.memoryMib !== undefined ? memoryGib(draft.memoryMib) : ''}
            className={FIELD}
          />
        </Field>
        {capsFullRuns ? (
          <Field label={`Runtime cap in hours, at most ${hoursLabel(backendInfo?.runtime.maximum_seconds)}`}>
            <input
              key={`hours-${draft.runtimeHours}`}
              name='runtimeHours'
              type='number'
              min={0}
              placeholder={`${defaultHours} by default`}
              defaultValue={draft.runtimeHours}
              className={FIELD}
            />
          </Field>
        ) : (
          <span className='text text-franka-blue-200'>
            {`${backendLabel(backend)} runs a full run without a runtime cap and stops a smoke run after ${hoursLabel(backendInfo?.runtime.smoke_maximum_seconds)}.`}
          </span>
        )}
      </FormDialog>
      <FormDialog
        title='Change hyperparameters'
        dialogRef={hyperparamsDialog}
        onSubmit={(form) =>
          setDraft((held) => ({
            ...held,
            hyperparams: hyperparamsFromForm(held.hyperparams, (name) => form.get(name), properties),
          }))
        }
      >
        {Object.entries(draft.hyperparams).map(([name, value]) => {
          const schema = properties?.[name]
          const type = schemaType(schema)
          if (type === 'boolean') {
            return (
              <label key={`${name}-${String(value)}`} className='text flex flex-row items-center gap-2'>
                <input type='checkbox' name={name} defaultChecked={Boolean(value)} />
                {name}
              </label>
            )
          }
          const numeric = type === 'integer' || type === 'number'
          return (
            <Field key={`${name}-${String(value)}`} label={name}>
              <input
                name={name}
                type={numeric ? 'number' : 'text'}
                step={type === 'integer' ? 1 : 'any'}
                min={schema?.minimum ?? schema?.exclusiveMinimum}
                max={schema?.maximum}
                defaultValue={value === null || value === undefined ? '' : String(value)}
                className={FIELD}
              />
            </Field>
          )
        })}
      </FormDialog>
      <dialog
        className='absolute backdrop:bg-black/80 open:inset-0 open:h-full open:w-full open:bg-transparent'
        ref={confirmDialog}
      >
        <Container spacing='wide' className='absolute inset-0 m-auto h-fit max-w-128'>
          <span>Start an AWS Batch job</span>
          <Separator />
          <span className='text'>
            {`Queue ${backendInfo?.queue ?? '?'}, ${previewGpus} GPUs, ${preview?.spec.resources?.vcpu ?? '?'} vCPUs and ${preview?.spec.resources?.memory_mib ?? '?'} MiB, for up to ${hoursLabel(preview?.spec.runtime_timeout_seconds)}. ${instanceNote(draft, preset)}`}{' '}
            <strong>This spends cloud money.</strong>
          </span>
          <div className='screen:gap-3 flex w-full flex-row items-center justify-between gap-2'>
            <Button type='button' variant='outline' onClick={() => confirmDialog.current?.close()}>
              Cancel
            </Button>
            <Button
              type='button'
              variant='primary'
              onClick={() => {
                confirmDialog.current?.close()
                send('submit', true)
              }}
            >
              Start the job
            </Button>
          </div>
        </Container>
      </dialog>
    </div>
  )
}

import { CircleStop, CopyPlus, Play, RefreshCw } from 'lucide-react'
import { data, isRouteErrorResponse, redirect, useFetcher, useNavigate } from 'react-router'

import usePollLoader from '@/api/polling/usePollLoader'
import errorDetail from '@/api/training/errors'
import { compactRef } from '@/artifacts/refs'
import Alert from '@/components/Alert'
import Button from '@/components/Button'
import Container from '@/components/Container'
import Separator from '@/components/Container/Separator'
import ContainerTitle from '@/components/Container/Title'
import { useToast } from '@/components/Toasts'
import Detail from '@/components/training/Detail'
import {
  backendLabel,
  effectiveBatch,
  hoursLabel,
  reasonDescription,
  splitSummary,
  stateLabel,
  stateTone,
  stepLabel,
  trackingSummary,
} from '@/components/training/format'
import LossChart from '@/components/training/LossChart'
import useJobStream from '@/components/training/useJobStream'
import { handoffLink } from '@/inference/handoff'
import { isLive } from '@/training/lifecycle'
import { streamIntervalMs } from '@/training/logStream'
import tryFetch from '@/utils/tryFetch'
import useLocalizedDateTime from '@/utils/useLocalizedDateTime'
import useOnFetcherSuccess from '@/utils/useOnFetcherSuccess'

import type { Route } from './+types/job'

export function meta({ params }: Route.MetaArgs) {
  return [{ title: `Franka Training -- ${params.job_id}` }]
}

const JOB_POLL_MS = 2000

export async function loader({ params, context: { TRAINING_CLIENT: training } }: Route.LoaderArgs) {
  const [result, backends] = await Promise.all([
    training.GET('/training/jobs/{job_id}', { params: { path: { job_id: params.job_id } } }).catch((error) => {
      console.error('The training service is unreachable', error)
      throw data({ message: 'The training service is unreachable' }, { status: 503 })
    }),
    tryFetch(training.GET('/training/backends')),
  ])
  const { status } = result.response
  // Same as a deleted episode: fall back to the list rather than an error page
  if (status === 404) throw redirect('/training')
  if (result.error || !result.data) {
    throw data({ message: errorDetail(result.error, `Job ${params.job_id} unavailable (${status})`) }, { status })
  }
  // The rendered argv and service internals stay server-side; the page shows what an operator acts on
  const { spec, state, reason, created_at, started_at, updated_at, output, progress } = result.data
  const streamMs = streamIntervalMs(backends, spec.backend)
  return { spec, state, reason, created_at, started_at, updated_at, output, progress, streamMs }
}

// The parent layout keeps polling, so this clears itself once the service answers again
export function ErrorBoundary({ error, params }: Route.ErrorBoundaryProps) {
  const message =
    isRouteErrorResponse(error) && typeof error.data?.message === 'string'
      ? error.data.message
      : 'The job could not be loaded'
  return (
    <Container spacing='wide' className='static'>
      <ContainerTitle>{`Job ${params.job_id}`}</ContainerTitle>
      <Alert>{message}</Alert>
    </Container>
  )
}

function useStamp(iso: string | null | undefined): string {
  const { date, time } = useLocalizedDateTime(iso)
  return iso ? `${date} ${time}` : '—'
}

function JobAction({ jobId, intent }: { jobId: string; intent: 'cancel' | 'publish' }) {
  const fetcher = useFetcher<{ message?: string }>()
  const toast = useToast()
  useOnFetcherSuccess(fetcher, () => {
    if (fetcher.data?.message) toast.show(fetcher.data.message, { variant: 'error' })
  })
  const Icon = intent === 'cancel' ? CircleStop : RefreshCw
  return (
    <fetcher.Form method='post' action='/api/training/job'>
      <input type='hidden' name='job_id' value={jobId} />
      <Button
        variant={intent === 'cancel' ? 'negative' : 'primary'}
        name='intent'
        value={intent}
        disabled={fetcher.state !== 'idle'}
      >
        <Icon className='stroke-franka-blue-600 h-4 w-4 fill-none' />
        {intent === 'cancel' ? 'Cancel job' : 'Retry publication'}
      </Button>
    </fetcher.Form>
  )
}

export default function TrainingJob({ loaderData: job }: Route.ComponentProps) {
  const live = isLive(job.state)
  usePollLoader(JOB_POLL_MS, live)
  const { events, lines, logsUnavailable } = useJobStream(job.spec.job_id, live, job.streamMs)
  const navigate = useNavigate()
  const created = useStamp(job.created_at)
  const started = useStamp(job.started_at)
  const updated = useStamp(job.updated_at)

  const { spec, progress } = job
  const hyperparams = spec.hyperparams as Record<string, unknown>
  const gpus = spec.resources?.gpu_count ?? 1
  const tracking = spec.tracking ? trackingSummary(spec.tracking) : undefined
  // Pinned by its manifest only once published; until then the spec names where it will land
  const output = job.output ? compactRef(job.output.uri, job.output.manifest_digest) : spec.output.uri
  const dataset = compactRef(spec.dataset.uri, spec.dataset.manifest_digest)
  const evalPoints = events.filter((event) => event.event === 'eval')
  const canCancel = live && job.state !== 'CANCELLING'
  const loadable = job.state === 'SUCCEEDED' && job.output
  const reasonHelp = job.reason ? reasonDescription(spec.backend, job.reason) : null

  return (
    <Container spacing='wide' className='static'>
      <ContainerTitle>{`Job ${spec.job_id}`}</ContainerTitle>
      <div className='grid w-full grid-flow-row grid-cols-4 gap-y-(--container-spacing)'>
        <Detail label='State' value={stateLabel(job.state)} className={stateTone(job.state)} />
        <Detail label='Step' value={stepLabel(job.state, progress) ?? '—'} />
        <Detail label='Train loss' value={progress?.loss?.toPrecision(4) ?? '—'} />
        <Detail label='Eval loss' value={progress?.eval_loss?.toPrecision(4) ?? '—'} />
        <Detail label='Created' value={created} />
        <Detail label='Started' value={started} />
        <Detail label='Last update' value={updated} wide />
      </div>
      {job.reason && (
        <Alert>
          {job.reason}
          {reasonHelp && <span className='block'>{reasonHelp}</span>}
        </Alert>
      )}
      <Separator />
      <ContainerTitle>Loss</ContainerTitle>
      <LossChart events={events} totalSteps={progress?.total ?? null} />
      {evalPoints.length > 0 && (
        <details>
          <summary className='text cursor-pointer'>Eval loss values</summary>
          <table className='text mt-2'>
            <tbody>
              {evalPoints.map((point) => (
                <tr key={point.step}>
                  <td className='pr-6 tabular-nums'>{point.step}</td>
                  <td className='tabular-nums'>{point.loss?.toPrecision(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
      <Separator />
      <ContainerTitle>Run</ContainerTitle>
      <div className='grid w-full grid-flow-row grid-cols-4 gap-y-(--container-spacing)'>
        <Detail label='Recipe' value={spec.recipe_id} />
        <Detail label='Backend' value={backendLabel(spec.backend)} />
        <Detail label='Kind' value={spec.smoke ? 'Smoke run' : 'Full run'} />
        <Detail label='Runtime cap' value={hoursLabel(spec.runtime_timeout_seconds)} />
        <Detail label='Dataset' value={dataset} wide />
        <Detail label='Output' value={output} wide />
        <Detail label='Policy interface' value={spec.policy_interface_digest ?? '—'} wide />
        <Detail label='GPUs' value={String(gpus)} />
        <Detail label='Effective batch' value={effectiveBatch(hyperparams, gpus)} />
        <Detail label='Steps' value={String(hyperparams.steps ?? '—')} />
        <Detail label='Learning rate' value={String(hyperparams.learning_rate ?? '—')} />
        {spec.split && <Detail label='Episodes' value={splitSummary(spec.split)} wide />}
        {tracking && <Detail label='Trackio' value={tracking} wide />}
        <Detail label='Image' value={spec.image_digest} wide />
      </div>
      <Separator />
      <ContainerTitle>Logs</ContainerTitle>
      <pre className='bg-franka-blue-600 max-h-96 overflow-auto rounded-sm p-3 font-mono text-xs text-white'>
        {lines.length ? lines.join('\n') : logsUnavailable ? 'Logs are unavailable for this job.' : 'No log lines yet.'}
      </pre>
      <Separator />
      <ContainerTitle>Actions</ContainerTitle>
      <div className='flex flex-row flex-wrap items-center gap-3'>
        {canCancel && <JobAction jobId={spec.job_id} intent='cancel' />}
        {job.state === 'PUBLISH_FAILED' && <JobAction jobId={spec.job_id} intent='publish' />}
        {loadable && (
          <Button
            variant='primary'
            type='button'
            onClick={() => void navigate(handoffLink(spec.recipe_id, job.output!))}
          >
            <Play className='stroke-franka-blue-600 h-4 w-4 fill-none' />
            Load in inference
          </Button>
        )}
        <Button
          variant='outline'
          type='button'
          onClick={() => void navigate(`/training/new?from=${encodeURIComponent(spec.job_id)}`)}
        >
          <CopyPlus className='stroke-franka-blue-600 h-4 w-4 fill-none' />
          New job from this one
        </Button>
      </div>
    </Container>
  )
}

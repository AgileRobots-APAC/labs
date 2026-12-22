import type { JobSpec, JobState, Progress } from '@/api/training/schemas'

const STATE_LABEL: Record<JobState, string> = {
  PENDING: 'Pending',
  SUBMITTED: 'Queued',
  RUNNING: 'Running',
  PUBLISHING: 'Publishing',
  CANCELLING: 'Cancelling',
  SUCCEEDED: 'Succeeded',
  FAILED: 'Failed',
  CANCELLED: 'Cancelled',
  PUBLISH_FAILED: 'Publish failed',
  UNKNOWN: 'Unknown',
}

const BACKEND_LABEL: Record<string, string> = { local: 'This station', aws_batch: 'AWS Batch' }

export const stateLabel = (state: JobState) => STATE_LABEL[state]

// Same outcome colours as an episode's success/failed label
export function stateTone(state: JobState): string | undefined {
  if (state === 'SUCCEEDED') return 'text-positive-600'
  if (state === 'FAILED' || state === 'PUBLISH_FAILED' || state === 'UNKNOWN') return 'text-negative-600'
  return undefined
}

export const backendLabel = (backend: string) => BACKEND_LABEL[backend] ?? backend

const AWS_BATCH_QUEUED_STATUS: Record<string, string> = {
  SUBMITTED: 'AWS Batch accepted the job; its scheduler has not evaluated it yet.',
  PENDING: 'The job waits on dependencies before it can be scheduled.',
  RUNNABLE:
    'The job waits in the queue for an instance. It stays here while capacity scales up, or indefinitely if no compute environment can fit its vCPU, memory and GPU request.',
  STARTING: 'An instance was assigned; it is pulling the container image and starting the job.',
}

// The AWS Batch adapter reports a queued job as "<STATUS>" or "<STATUS>: <statusReason>"
export function reasonDescription(backend: string, reason: string): string | null {
  if (backend !== 'aws_batch') return null
  return AWS_BATCH_QUEUED_STATUS[reason.split(':', 1)[0]] ?? null
}

// Publishing reports the upload, not a training step
export function stepLabel(state: JobState, progress: Progress | null | undefined): string | null {
  return progress && state !== 'PUBLISHING' ? `${progress.current} / ${progress.total ?? '?'}` : null
}

export function effectiveBatch(hyperparams: Record<string, unknown>, gpus: number): string {
  const batch = Number(hyperparams.batch_size ?? 1)
  return `${batch} × ${gpus} = ${batch * gpus}`
}

export function splitSummary(split: { train: readonly unknown[]; eval: readonly unknown[]; test: readonly unknown[] }) {
  return `${split.train.length} train · ${split.eval.length} eval · ${split.test.length} test`
}

// null is a job that runs uncapped
export const hoursLabel = (seconds: number | null | undefined) =>
  seconds === null ? 'none' : `${Math.round((seconds ?? 0) / 3600)} h`

export function trackingSummary(tracking: NonNullable<JobSpec['tracking']>): string {
  return `${tracking.project} / ${tracking.run_name} (local store)`
}

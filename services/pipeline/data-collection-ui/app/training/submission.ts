import type { CompactSubmitJob } from '@/api/training/schemas'

export type Backend = 'local' | 'aws_batch'

export type SubmitBody = {
  intent: 'preview' | 'submit'
  backend: Backend
  request: CompactSubmitJob
  confirmedCloudSpend: boolean
}

// The request itself is left for the service to validate
export function parseSubmitBody(value: unknown): SubmitBody | null {
  if (typeof value !== 'object' || value === null) return null
  const { intent, backend, request, confirmedCloudSpend = false } = value as Record<string, unknown>
  if (intent !== 'preview' && intent !== 'submit') return null
  if (backend !== 'local' && backend !== 'aws_batch') return null
  if (typeof request !== 'object' || request === null || typeof confirmedCloudSpend !== 'boolean') return null
  return { intent, backend, request: request as CompactSubmitJob, confirmedCloudSpend }
}

// Enforced by the submit action, not the browser: the page only mirrors these checks
export function submitRefusal(body: SubmitBody, blockers: readonly string[]): string | null {
  if (body.intent === 'preview') return null
  if (blockers.length > 0) return 'Submission refused'
  if (body.backend === 'aws_batch' && !body.confirmedCloudSpend) return 'Confirm the AWS Batch cost first'
  return null
}

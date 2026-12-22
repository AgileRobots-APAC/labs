import { data } from 'react-router'

import { TRAINING_CONFIG } from '@/api/training/config.server'
import errorDetail from '@/api/training/errors'
import { cloudSubmitBlockers, localSubmitBlockers, localSubmitWarnings } from '@/training/gates'
import { parseSubmitBody, type SubmitBody, submitRefusal } from '@/training/submission'
import tryFetch from '@/utils/tryFetch'

import type { Route } from './+types/submit'

type Clients = Pick<Route.ActionArgs['context'], 'TRAINING_CLIENT' | 'INFERENCE_CLIENT'>

export async function action({ request, context }: Route.ActionArgs) {
  const body = parseSubmitBody(await request.json().catch(() => null))
  if (!body) return data({ blockers: [], error: 'Malformed submission' }, { status: 400 })
  try {
    return await submit(body, context)
  } catch (error) {
    console.error('Training submission failed', error)
    return data({ blockers: [], error: 'The training service is unreachable' }, { status: 503 })
  }
}

async function gatesFor(
  backend: SubmitBody['backend'],
  clients: Clients,
): Promise<{ blockers: string[]; warnings: string[] }> {
  if (backend === 'aws_batch') return { blockers: cloudSubmitBlockers(TRAINING_CONFIG.allowCloudSubmit), warnings: [] }
  const [inference, station] = await Promise.all([
    tryFetch(clients.INFERENCE_CLIENT.GET('/inference/status')),
    tryFetch(clients.TRAINING_CLIENT.GET('/training/station')),
  ])
  return { blockers: localSubmitBlockers(inference, station), warnings: localSubmitWarnings(station) }
}

async function submit(body: SubmitBody, clients: Clients) {
  const { TRAINING_CLIENT: training } = clients
  const { blockers, warnings } = await gatesFor(body.backend, clients)
  const options = { body: body.request }

  if (body.intent === 'preview') {
    const dryRun =
      body.backend === 'local'
        ? await training.POST('/training/jobs/local/dry-run', options)
        : await training.POST('/training/jobs/s3/dry-run', options)
    if (dryRun.error)
      return data({ blockers, warnings, error: errorDetail(dryRun.error, `Preview failed (${dryRun.response.status})`) })
    return data({ blockers, warnings, preview: dryRun.data })
  }

  const refusal = submitRefusal(body, blockers)
  if (refusal) return data({ blockers, warnings, error: refusal }, { status: 409 })
  const submitted =
    body.backend === 'local'
      ? await training.POST('/training/jobs/local', options)
      : await training.POST('/training/jobs/s3', options)
  if (submitted.error) {
    const error = errorDetail(submitted.error, `Submit failed (${submitted.response.status})`)
    return data({ blockers, warnings, error }, { status: submitted.response.status })
  }
  return data({ blockers, warnings, jobId: submitted.data.spec.job_id })
}

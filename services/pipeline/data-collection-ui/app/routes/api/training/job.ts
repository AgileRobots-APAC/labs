import { data } from 'react-router'

import errorDetail from '@/api/training/errors'
import orUnreachable from '@/utils/orUnreachable'

import type { Route } from './+types/job'

export async function action({ request, context: { TRAINING_CLIENT: training } }: Route.ActionArgs) {
  const form = await request.formData()
  const intent = form.get('intent')
  const jobId = form.get('job_id')
  if (typeof jobId !== 'string' || (intent !== 'cancel' && intent !== 'publish')) {
    return data({ message: 'job_id and a cancel or publish intent are required' }, { status: 400 })
  }
  const path = intent === 'cancel' ? '/training/jobs/{job_id}/cancel' : '/training/jobs/{job_id}/publish'
  return orUnreachable('training', async () => {
    const result = await training.POST(path, { params: { path: { job_id: jobId } } })
    if (result.error) {
      return data({ message: errorDetail(result.error, `${intent} failed`) }, { status: result.response.status })
    }
    return data({ state: result.data.state })
  })
}

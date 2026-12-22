import { data } from 'react-router'

import tryFetch from '@/utils/tryFetch'

import type { Route } from './+types/stream'

// Only what the page does not hold yet, so a 60k-step run is not re-sent on every poll
export async function loader({ request, context: { TRAINING_CLIENT: training } }: Route.LoaderArgs) {
  const query = new URL(request.url).searchParams
  const jobId = query.get('job') ?? ''
  const after = Number.parseInt(query.get('after') ?? '0', 10)
  const cursor = query.get('cursor')
  const path = { job_id: jobId }

  // Independent: logs vanish with a removed container, and that must not hide the loss curve
  const [events, logs] = await Promise.all([
    tryFetch(training.GET('/training/jobs/{job_id}/progress', { params: { path, query: { after } } })),
    tryFetch(training.GET('/training/jobs/{job_id}/logs', { params: { path, query: cursor ? { cursor } : {} } })),
  ])
  if (events === null && logs === null) return data({ message: 'Training service unavailable' }, { status: 502 })
  return data({
    events: events ?? [],
    lines: logs?.lines ?? [],
    nextCursor: logs?.next_cursor ?? null,
    logsUnavailable: logs === null,
  })
}

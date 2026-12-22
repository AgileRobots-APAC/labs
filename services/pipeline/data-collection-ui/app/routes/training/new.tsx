import { TRAINING_CONFIG } from '@/api/training/config.server'
import NewJobForm from '@/components/training/NewJobForm'
import tryFetch from '@/utils/tryFetch'

import type { Route } from './+types/new'

export function meta() {
  return [{ title: 'Franka Training -- New job' }]
}

export async function loader({ request, context: { TRAINING_CLIENT: training } }: Route.LoaderArgs) {
  // ?from=<job_id> starts the form from that job's parameters
  const from = new URL(request.url).searchParams.get('from')
  const [recipes, presets, backends, models, job] = await Promise.all([
    tryFetch(training.GET('/training/recipes')),
    tryFetch(training.GET('/training/presets')),
    tryFetch(training.GET('/training/backends')),
    tryFetch(training.GET('/training/models')),
    from ? tryFetch(training.GET('/training/jobs/{job_id}', { params: { path: { job_id: from } } })) : null,
  ])
  return {
    template: from ? { jobId: from, spec: job?.spec ?? null, request: job?.request ?? null } : undefined,
    recipes: recipes ?? [],
    presets: presets ?? [],
    backends: backends ?? [],
    models: models ?? [],
    allowCloudSubmit: TRAINING_CONFIG.allowCloudSubmit,
  }
}

// The layout's Training service card already reports an offline or unauthorised service
export default function NewTrainingJob({ loaderData }: Route.ComponentProps) {
  // Keyed by the template so following another job's "New job from this one" starts afresh
  return <NewJobForm key={loaderData.template?.jobId ?? ''} {...loaderData} />
}

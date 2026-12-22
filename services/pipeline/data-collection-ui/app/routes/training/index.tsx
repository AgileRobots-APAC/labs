import { NavLink, Outlet } from 'react-router'

import usePollLoader from '@/api/polling/usePollLoader'
import type { JobListing } from '@/api/training/schemas'
import { stepLabel } from '@/components/training/format'
import JobLink, { type JobSummary } from '@/components/training/JobLink'
import TrainingService from '@/components/training/TrainingService'
import { serviceStatus } from '@/training/service'
import tryFetch from '@/utils/tryFetch'

import type { Route } from './+types/index'

export function meta() {
  return [{ title: 'Franka Training' }, { name: 'description', content: 'Train policies on the station or AWS Batch' }]
}

// The reconciler writes records every poll interval (15 s by default), so faster polling shows nothing new
const LIST_POLL_MS = 5000

function summary(job: JobListing): JobSummary {
  const step = stepLabel(job.state, job.progress)
  return {
    id: job.spec.job_id,
    state: job.state,
    recipe: job.spec.recipe_id,
    backend: job.spec.backend,
    dataset: job.spec.dataset.uri,
    step,
    loss: step === null ? null : (job.progress?.loss ?? null),
    stale: job.stale,
    createdAt: job.created_at,
  }
}

export async function loader({ context: { TRAINING_CLIENT: training } }: Route.LoaderArgs) {
  const [jobs, health, station] = await Promise.all([
    training.GET('/training/jobs').catch(() => null),
    tryFetch(training.GET('/health')),
    tryFetch(training.GET('/training/station')),
  ])
  const status = serviceStatus(jobs?.response.status ?? null)
  const summaries = (jobs?.data ?? []).map(summary).toSorted((a, b) => b.createdAt.localeCompare(a.createdAt))
  return { status, health, station, jobs: summaries }
}

export default function Training({ loaderData: { status, health, station, jobs } }: Route.ComponentProps) {
  usePollLoader(LIST_POLL_MS)

  return (
    <main className='screen:gap-5 screen:p-5 grid h-full min-h-0 w-full grid-flow-row grid-cols-6 gap-3 p-3'>
      <div className='screen:gap-5 col-span-2 flex min-h-0 flex-col gap-3'>
        <TrainingService status={status} health={health} station={station} />
        <div className='relative min-h-0 w-full flex-1 overflow-hidden'>
          <div className='hidden-scrollbar screen:pb-30 flex h-full w-full flex-col gap-1 overflow-x-hidden overflow-y-auto pb-25'>
            <div className='flex flex-row items-center justify-between px-1 pb-1'>
              <p className='text text-pastel-grey-400'>{jobs.length} jobs</p>
              {status === 'online' && (
                <div className='flex flex-row gap-2'>
                  <NavLink to='/training/artifacts' className='action keyboard-focus rounded-sm px-2 py-1'>
                    Published outputs
                  </NavLink>
                  <NavLink to='/training/new' className='action keyboard-focus rounded-sm px-2 py-1'>
                    New job
                  </NavLink>
                </div>
              )}
            </div>
            {jobs.map((job) => (
              <JobLink key={job.id} {...job} />
            ))}
          </div>
          <div className='screen:h-30 pointer-events-none absolute right-0 bottom-0 left-0 h-25 w-full bg-gradient-to-b from-transparent to-white' />
        </div>
      </div>
      <div className='col-span-4 min-h-0 overflow-y-auto'>
        <Outlet />
      </div>
    </main>
  )
}

import { NavLink } from 'react-router'

import usePollLoader from '@/api/polling/usePollLoader'
import { compactRef } from '@/artifacts/refs'
import Alert from '@/components/Alert'
import Container from '@/components/Container'
import ContainerTitle from '@/components/Container/Title'
import { inferenceUseLabel } from '@/training/artifacts'
import tryFetch from '@/utils/tryFetch'

import type { Route } from './+types/artifacts'

export function meta() {
  return [{ title: 'Franka Training -- Published outputs' }]
}

// Inference staging changes per download phase, so the job list's cadence shows every change
const REPORT_POLL_MS = 5000

export async function loader({ context: { TRAINING_CLIENT: training } }: Route.LoaderArgs) {
  return { report: await tryFetch(training.GET('/training/artifacts')) }
}

function JobLinks({ ids }: { ids: readonly string[] }) {
  if (ids.length === 0) return <>—</>
  return (
    <span className='flex flex-col'>
      {ids.map((id) => (
        <NavLink key={id} className='underline' to={`/training/jobs/${id}`}>
          {id}
        </NavLink>
      ))}
    </span>
  )
}

export default function TrainingArtifacts({ loaderData: { report } }: Route.ComponentProps) {
  usePollLoader(REPORT_POLL_MS)

  return (
    <Container spacing='wide' className='static'>
      <ContainerTitle>Published outputs</ContainerTitle>
      {!report && <Alert>Training service unavailable: published outputs not listed.</Alert>}
      {report?.inference_unavailable && <Alert>{`Inference use unknown: ${report.inference_unavailable}`}</Alert>}
      {report && report.outputs.length === 0 && <p className='text'>No job has published an output yet.</p>}
      {report && report.outputs.length > 0 && (
        <table className='text w-full table-fixed text-left'>
          <thead className='text-franka-blue-200'>
            <tr>
              <th className='w-2/5 pb-2'>Output</th>
              <th className='pb-2'>Produced by</th>
              <th className='pb-2'>Inference</th>
              <th className='pb-2'>Trained on by</th>
            </tr>
          </thead>
          <tbody>
            {report.outputs.map(({ output, job_id, recipe_id, dataset, inference, base_of }) => {
              const ref = compactRef(output.uri, output.manifest_digest)
              return (
                <tr key={job_id} className='align-top'>
                  <td className='truncate pr-4 pb-3' title={ref}>
                    <span className='font-mono text-xs'>{ref}</span>
                    <br />
                    <span className='text-franka-blue-200'>
                      {recipe_id} · {dataset ? dataset.uri : 'no stored dataset'}
                    </span>
                  </td>
                  <td className='pr-4 pb-3'>
                    <JobLinks ids={[job_id]} />
                  </td>
                  <td className='pr-4 pb-3'>{inferenceUseLabel(inference)}</td>
                  <td className='pb-3'>
                    <JobLinks ids={base_of} />
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      )}
    </Container>
  )
}

import { describe, expect, it } from 'vitest'

import { loader } from './job'

type Reply = { data?: unknown; error?: unknown; response: { status: number } }

function load(job: () => Promise<Reply>) {
  const GET = (path: string) => (path === '/training/jobs/{job_id}' ? job() : Promise.reject(new Error('unused')))
  const args = { params: { job_id: 'job-a' }, context: { TRAINING_CLIENT: { GET } } }
  return loader(args as unknown as Parameters<typeof loader>[0])
}

async function thrown(promise: Promise<unknown>): Promise<unknown> {
  return promise.then(
    () => expect.fail('the loader returned'),
    (error: unknown) => error,
  )
}

describe('training job loader', () => {
  it('falls back to the job list for a job that does not exist', async () => {
    const error = await thrown(load(async () => ({ error: { detail: 'no job' }, response: { status: 404 } })))

    expect(error).toBeInstanceOf(Response)
    expect((error as Response).headers.get('Location')).toBe('/training')
  })

  it('shows any other failure instead of hiding it behind the list', async () => {
    const error = await thrown(load(async () => ({ error: { detail: 'store corrupt' }, response: { status: 500 } })))

    expect(error).toMatchObject({ data: { message: 'store corrupt' }, init: { status: 500 } })
  })

  it('answers 503 instead of crashing when the training service is unreachable', async () => {
    const error = await thrown(
      load(async () => {
        throw new TypeError('fetch failed')
      }),
    )

    expect(error).toMatchObject({ data: { message: 'The training service is unreachable' }, init: { status: 503 } })
  })
})

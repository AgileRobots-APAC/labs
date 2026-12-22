import { beforeEach, describe, expect, it, vi } from 'vitest'

import { action } from './submit'

const config = vi.hoisted(() => ({ port: '3003', allowCloudSubmit: true }))
vi.mock('@/api/training/config.server', () => ({ TRAINING_CONFIG: config }))

type Reply = { data?: unknown; error?: unknown; response: { status: number } }

const ok = (data: unknown): Reply => ({ data, response: { status: 200 } })
const idleStation = ok({
  checks: [
    { name: 'gpu_consumers', status: 'PASS', evidence: ['none observed'] },
    { name: 'training_containers', status: 'PASS', evidence: ['none observed'] },
  ],
})
const unloaded = ok({ state: 'IDLE', policy_type: null, checkpoint: null, instruction: '' })
const submitted = ok({ spec: { job_id: 'job-a' } })

function submit(body: object, replies: { inference?: Reply | Error; station?: Reply } = {}) {
  const posts: string[] = []
  const answer = (reply: Reply | Error) => (reply instanceof Error ? Promise.reject(reply) : Promise.resolve(reply))
  const context = {
    INFERENCE_CLIENT: { GET: () => answer(replies.inference ?? unloaded) },
    TRAINING_CLIENT: {
      GET: () => answer(replies.station ?? idleStation),
      POST: (path: string) => {
        posts.push(path)
        return Promise.resolve(submitted)
      },
    },
  }
  const request = new Request('http://ui/api/training/submit', {
    method: 'POST',
    body: JSON.stringify({ intent: 'submit', request: { recipe_id: 'gr00t' }, ...body }),
  })
  const args = { request, context } as unknown as Parameters<typeof action>[0]
  return { posts, result: action(args) as Promise<{ data: { blockers: string[]; error?: string; jobId?: string } }> }
}

describe('training submit action', () => {
  beforeEach(() => {
    config.allowCloudSubmit = true
  })

  it('submits a local job on an idle station whose inference holds no policy', async () => {
    const { posts, result } = submit({ backend: 'local' })

    expect((await result).data.jobId).toBe('job-a')
    expect(posts).toEqual(['/training/jobs/local'])
  })

  it.each([
    ['inference holds a policy', { inference: ok({ state: 'PAUSED', policy_type: 'gr00t', checkpoint: 'pick' }) }],
    ['inference is unreachable', { inference: new TypeError('fetch failed') }],
    ['the station report is unavailable', { station: { error: { detail: 'boom' }, response: { status: 500 } } }],
  ])('never posts a local job while %s', async (_case, replies) => {
    const { posts, result } = submit({ backend: 'local' }, replies)

    expect((await result).data.error).toBe('Submission refused')
    expect(posts).toEqual([])
  })

  it('never posts an AWS Batch job without the cost confirmation', async () => {
    const { posts, result } = submit({ backend: 'aws_batch' })

    expect((await result).data.error).toBe('Confirm the AWS Batch cost first')
    expect(posts).toEqual([])
  })

  it('never posts an AWS Batch job while the deployment disallows it, confirmed or not', async () => {
    config.allowCloudSubmit = false
    const { posts, result } = submit({ backend: 'aws_batch', confirmedCloudSpend: true })

    expect((await result).data.error).toBe('Submission refused')
    expect(posts).toEqual([])
  })

  it('submits a confirmed AWS Batch job the deployment allows', async () => {
    const { posts, result } = submit({ backend: 'aws_batch', confirmedCloudSpend: true })

    expect((await result).data.jobId).toBe('job-a')
    expect(posts).toEqual(['/training/jobs/s3'])
  })
})

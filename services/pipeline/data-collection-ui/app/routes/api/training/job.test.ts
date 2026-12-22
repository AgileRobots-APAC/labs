import { describe, expect, it } from 'vitest'

import { action } from './job'

describe('training job action', () => {
  it('answers 503 instead of crashing when the training service is unreachable', async () => {
    const form = new FormData()
    form.set('intent', 'cancel')
    form.set('job_id', 'job-a')
    const POST = () => Promise.reject(new TypeError('fetch failed'))
    const args = {
      request: new Request('http://ui/api/training/job', { method: 'POST', body: form }),
      context: { TRAINING_CLIENT: { POST } },
    } as unknown as Parameters<typeof action>[0]

    expect(await action(args)).toMatchObject({
      data: { message: 'The training service is unreachable' },
      init: { status: 503 },
    })
  })
})

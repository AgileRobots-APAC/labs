import { describe, expect, it } from 'vitest'

import { action } from './model'

describe('training model action', () => {
  it('answers 503 instead of crashing when the training service is unreachable', async () => {
    const form = new FormData()
    form.set('recipe_id', 'gr00t')
    const POST = () => Promise.reject(new TypeError('fetch failed'))
    const args = {
      request: new Request('http://ui/api/training/model', { method: 'POST', body: form }),
      context: { TRAINING_CLIENT: { POST } },
    } as unknown as Parameters<typeof action>[0]

    expect(await action(args)).toMatchObject({
      data: { message: 'The training service is unreachable' },
      init: { status: 503 },
    })
  })
})

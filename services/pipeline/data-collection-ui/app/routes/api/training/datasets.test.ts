import { describe, expect, it } from 'vitest'

import { loader, shouldRevalidate } from './datasets'

const catalog = { datasets: [{ uri: 'local:pick', backends: ['local'] }], unavailable: [] }

function context(GET: () => Promise<unknown>) {
  return { context: { TRAINING_CLIENT: { GET } } } as unknown as Parameters<typeof loader>[0]
}

describe('datasets resource', () => {
  it('returns the service catalog', async () => {
    expect(await loader(context(async () => ({ data: catalog })))).toEqual(catalog)
  })

  it('reports an unreachable service instead of an empty catalog', async () => {
    const result = await loader(
      context(async () => {
        throw new Error('ECONNREFUSED')
      }),
    )

    expect(result).toEqual({ datasets: [], unavailable: ['Training service unavailable: datasets not listed'] })
  })

  it('reports a refusal by the service as a refusal, not an outage', async () => {
    const result = await loader(
      context(async () => ({ error: { detail: 'invalid token' }, response: { status: 401 } })),
    )

    expect(result).toEqual({ datasets: [], unavailable: ['Datasets not listed: invalid token'] })
  })

  it('lists only on request, never on a poll or after an action', () => {
    expect(shouldRevalidate()).toBe(false)
  })
})

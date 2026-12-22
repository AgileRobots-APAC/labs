import { describe, expect, it } from 'vitest'

import { isLive } from './lifecycle'

describe('isLive', () => {
  it('follows a job until it settles, including a publication awaiting retry as settled', () => {
    expect(
      ['PENDING', 'SUBMITTED', 'RUNNING', 'PUBLISHING', 'CANCELLING'].every((state) => isLive(state as never)),
    ).toBe(true)
    expect(
      ['SUCCEEDED', 'FAILED', 'CANCELLED', 'PUBLISH_FAILED', 'UNKNOWN'].some((state) => isLive(state as never)),
    ).toBe(false)
  })
})

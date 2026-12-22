import { describe, expect, it } from 'vitest'

import { serviceLabel, serviceStatus } from './service'

describe('serviceStatus', () => {
  it('reads the job listing answer', () => {
    expect(serviceStatus(null)).toBe('offline')
    expect(serviceStatus(200)).toBe('online')
    expect(serviceStatus(401)).toBe('unauthorized')
  })

  it('never reports a failing service as online', () => {
    expect(serviceStatus(500)).toBe('failing')
    expect(serviceStatus(403)).toBe('failing')
  })
})

describe('serviceLabel', () => {
  it('names why the service is not usable', () => {
    expect(serviceLabel('offline', null)).toBe('Offline')
    expect(serviceLabel('unauthorized', null)).toBe('Unauthorized')
    expect(serviceLabel('failing', null)).toBe('Error')
  })

  it('shows a degraded health report only for a reachable service', () => {
    const degraded = { status: 'degraded' as const, reasons: ['disk full'], credentials: null }

    expect(serviceLabel('online', degraded)).toBe('Degraded')
    expect(serviceLabel('online', null)).toBe('Online')
  })
})

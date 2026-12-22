import { describe, expect, it } from 'vitest'

import { engineAlert } from './engineAlert'

const ready = { ready: true, missing_topics: [], stale_topics: [] }
const blocked = { ready: false, missing_topics: ['/joints'], stale_topics: [] }

describe('engineAlert', () => {
  it('explains an automatic pause with its reason', () => {
    expect(
      engineAlert({ state: 'PAUSED', ready: true, inputs: ready, pauseReason: 'control step failed: timeout' }),
    ).toBe('Paused automatically: control step failed: timeout. Fix the cause, then start again.')
  })

  it('prefers the pause reason over the live input readiness', () => {
    expect(
      engineAlert({
        state: 'PAUSED',
        ready: false,
        inputs: blocked,
        pauseReason: 'policy inputs unavailable: missing /joints',
      }),
    ).toBe('Paused automatically: policy inputs unavailable: missing /joints. Fix the cause, then start again.')
  })

  it('falls back to the input readiness when the operator paused', () => {
    expect(engineAlert({ state: 'PAUSED', ready: false, inputs: blocked })).toBe(
      '1 input topic unavailable. Change model lists them.',
    )
  })

  it('invites a start when paused, ready, and without a reason', () => {
    expect(engineAlert({ state: 'PAUSED', ready: true, inputs: ready, pauseReason: null })).toBe(
      'Ready to start. The robot will move once started.',
    )
  })

  it('reports an unreachable service before anything else', () => {
    expect(engineAlert({ state: 'PAUSED', ready: true, offline: true, pauseReason: 'x' })).toBe(
      'The inference service is unreachable. Start it to control a policy.',
    )
  })
})

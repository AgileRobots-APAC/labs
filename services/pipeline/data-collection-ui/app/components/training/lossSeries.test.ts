import { describe, expect, it } from 'vitest'

import type { ProgressEvent } from '@/api/training/schemas'

import { lossPoints, nearestAtOrBefore, thin, ticks, zoomDomain } from './lossSeries'

const event = (kind: 'step' | 'eval', step: number, loss: number | null) =>
  ({ event: kind, step, loss }) as ProgressEvent

describe('loss series', () => {
  it('keeps the requested kind that reports a loss', () => {
    const events = [event('step', 1, 0.9), event('eval', 1, 0.8), event('step', 2, null)]

    expect(lossPoints(events, 'step')).toEqual([{ step: 1, loss: 0.9 }])
  })

  it('thins to the limit and keeps the last point exact', () => {
    const series = Array.from({ length: 10 }, (_, step) => ({ step, loss: step }))
    const thinned = thin(series, 4)

    expect(thinned.length).toBeLessThanOrEqual(5)
    expect(thinned.at(-1)).toEqual({ step: 9, loss: 9 })
    expect(thin(series, 10)).toBe(series)
  })

  it('places ticks on 1-2-5 steps within the range', () => {
    expect(ticks(0, 1000, 4)).toEqual([0, 500, 1000])
    expect(ticks(0, 0.9, 4)).toEqual([0, 0.5])
    expect(ticks(0.018, 0.031, 4)).toEqual([0.02, 0.025, 0.03])
    expect(ticks(0, 0, 4)).toEqual([0])
  })

  it('zooms past the initial drop and fits the loss to what remains', () => {
    const train = [
      { step: 0, loss: 1 },
      { step: 100, loss: 0.5 },
      { step: 200, loss: 0.08 },
      { step: 300, loss: 0.06 },
      { step: 400, loss: 0.04 },
    ]
    const evaluation = [
      { step: 100, loss: 0.6 },
      { step: 400, loss: 0.05 },
    ]

    const domain = zoomDomain(train, evaluation)!

    expect(domain.step).toEqual([200, 400])
    expect(domain.loss[0]).toBeCloseTo(0.038)
    expect(domain.loss[1]).toBeCloseTo(0.082)
  })

  it('has nothing to zoom into with a single step left', () => {
    expect(zoomDomain([{ step: 5, loss: 1 }], [])).toBeNull()
    expect(zoomDomain([], [])).toBeNull()
  })

  it('finds the latest point at or before a step', () => {
    const series = [
      { step: 10, loss: 1 },
      { step: 20, loss: 2 },
    ]

    expect(nearestAtOrBefore(series, 15)).toEqual({ step: 10, loss: 1 })
    expect(nearestAtOrBefore(series, 5)).toBeNull()
  })
})

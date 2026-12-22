import { describe, expect, it } from 'vitest'

import {
  backendLabel,
  effectiveBatch,
  hoursLabel,
  reasonDescription,
  splitSummary,
  stateLabel,
  stateTone,
  stepLabel,
  trackingSummary,
} from './format'

describe('job formatting', () => {
  it('labels states and colours only the outcomes', () => {
    expect(stateLabel('SUBMITTED')).toBe('Queued')
    expect(stateTone('SUCCEEDED')).toBe('text-positive-600')
    expect(stateTone('PUBLISH_FAILED')).toBe('text-negative-600')
    expect(stateTone('RUNNING')).toBeUndefined()
  })

  it('names backends for operators', () => {
    expect(backendLabel('local')).toBe('This station')
    expect(backendLabel('aws_batch')).toBe('AWS Batch')
    expect(backendLabel('echo')).toBe('echo')
  })

  it('explains a queued AWS Batch status, with or without its status reason', () => {
    expect(reasonDescription('aws_batch', 'RUNNABLE')).toMatch(/waits in the queue for an instance/)
    expect(reasonDescription('aws_batch', 'STARTING: pulling image')).toMatch(/pulling the container image/)
    expect(reasonDescription('aws_batch', 'Essential container in task exited')).toBeNull()
    expect(reasonDescription('local', 'RUNNABLE')).toBeNull()
  })

  it('hides the training step once publishing, where it no longer moves', () => {
    expect(stepLabel('RUNNING', { current: 20, total: 100 })).toBe('20 / 100')
    expect(stepLabel('RUNNING', { current: 20 })).toBe('20 / ?')
    expect(stepLabel('PUBLISHING', { current: 100, total: 100 })).toBeNull()
    expect(stepLabel('PENDING', null)).toBeNull()
  })

  it('spells out the effective batch across GPUs', () => {
    expect(effectiveBatch({ batch_size: 32 }, 8)).toBe('32 × 8 = 256')
    expect(effectiveBatch({}, 2)).toBe('1 × 2 = 2')
  })

  it('summarises a split and a runtime cap', () => {
    expect(splitSummary({ train: [1, 2, 3], eval: [4], test: [] })).toBe('3 train · 1 eval · 0 test')
    expect(hoursLabel(5400)).toBe('2 h')
    expect(hoursLabel(null)).toBe('none')
    expect(hoursLabel(undefined)).toBe('0 h')
  })
})

describe('tracking summary', () => {
  const run = { project: 'labs', run_name: 'gr00t-job-1' }

  it('names the project and run in the local store', () => {
    expect(trackingSummary(run)).toBe('labs / gr00t-job-1 (local store)')
  })
})

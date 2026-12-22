import { describe, expect, it } from 'vitest'

import { advance, appendTail, START, streamIntervalMs, streamQuery } from './logStream'

const page = (lines: string[], nextCursor: string | null = null, events: unknown[] = []) => ({
  events,
  lines,
  nextCursor,
})

describe('log stream position', () => {
  it('asks for everything on the first poll', () => {
    expect(streamQuery('job-a', START).toString()).toBe('job=job-a&after=0')
  })

  it('stays at the start while the backend has no log yet', () => {
    expect(streamQuery('job-a', advance(START, page([]))).has('cursor')).toBe(false)
  })

  it('resumes from the cursor the backend hands out', () => {
    const position = advance(START, page(['a'], 'f/123'))

    expect(streamQuery('job-a', position).get('cursor')).toBe('f/123')
  })

  it('keeps its cursor when a page comes without one', () => {
    expect(advance(advance(START, page(['a'], 'f/123')), page([])).cursor).toBe('f/123')
  })

  it('counts progress events so only new ones are requested', () => {
    const position = advance(advance(START, page([], null, [{}, {}])), page([], null, [{}]))

    expect(streamQuery('job-a', position).get('after')).toBe('3')
  })
})

describe('appendTail', () => {
  it('keeps only the newest lines', () => {
    expect(appendTail(['a', 'b'], ['c', 'd'], 3)).toEqual(['b', 'c', 'd'])
  })

  it('returns the held array when nothing is new, so React skips the render', () => {
    const held = ['a']

    expect(appendTail(held, [], 3)).toBe(held)
  })
})

describe('streamIntervalMs', () => {
  const backends = [
    { name: 'local', progress_refresh_seconds: 5 },
    { name: 'aws_batch', progress_refresh_seconds: 30 },
  ]

  it('polls as often as the job backend can report something new', () => {
    expect(streamIntervalMs(backends, 'aws_batch')).toBe(30_000)
    expect(streamIntervalMs(backends, 'local')).toBe(5000)
  })

  it('falls back to the local cadence when the backend is not listed', () => {
    expect(streamIntervalMs(null, 'aws_batch')).toBe(5000)
    expect(streamIntervalMs(backends, 'echo')).toBe(5000)
  })
})

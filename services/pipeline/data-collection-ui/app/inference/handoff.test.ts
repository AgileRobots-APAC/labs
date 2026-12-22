import { describe, expect, it } from 'vitest'

import type { AvailableCheckpoint } from '@/api/inference/schemas'

import { handoffLink, readHandoff, withHandoff } from './handoff'

const digest = `sha256:${'1'.repeat(64)}`
const staged: AvailableCheckpoint = {
  ref: 'local:s3__b__published__pick',
  relative_ref: 's3__b__published__pick',
  source: 'local',
  staged: true,
  provenance: {
    job_id: 'job-1',
    dataset_manifest_digest: `sha256:${'d'.repeat(64)}`,
    step: 4000,
    manifest_digest: digest,
  },
}
const legacy: AvailableCheckpoint = { ref: 'local:old', relative_ref: 'old', source: 'local', staged: true }

const searchOf = (link: string) => new URL(link, 'http://ui').searchParams

describe('handoffLink', () => {
  it('hands a published output to inference by policy type, ref and manifest digest', () => {
    const link = new URL(handoffLink('gr00t', { uri: 's3:b/published/pick', manifest_digest: digest }), 'http://ui')

    expect(link.pathname).toBe('/inference')
    expect(Object.fromEntries(link.searchParams)).toEqual({ type: 'gr00t', ref: 's3:b/published/pick', digest })
  })

  it('hands an output published without a manifest over by ref alone', () => {
    expect(Object.fromEntries(searchOf(handoffLink('gr00t', { uri: 'local:old' })))).toEqual({
      type: 'gr00t',
      ref: 'local:old',
    })
  })
})

describe('readHandoff', () => {
  it('reads back what handoffLink wrote, for the type it was trained as', () => {
    const search = searchOf(handoffLink('gr00t', { uri: 's3:b/published/pick', manifest_digest: digest }))

    expect(readHandoff(search, 'gr00t')).toEqual({ ref: 's3:b/published/pick', digest })
    expect(readHandoff(searchOf(handoffLink('gr00t', { uri: 'local:old' })), 'gr00t')).toEqual({
      ref: 'local:old',
      digest: null,
    })
  })

  it('offers nothing to another type, or when no type is selected', () => {
    const search = searchOf(handoffLink('gr00t', { uri: 'local:old' }))

    expect(readHandoff(search, 'pi05')).toBeNull()
    expect(readHandoff(search, null)).toBeNull()
  })

  it('is absent without a ref', () => {
    expect(readHandoff(new URLSearchParams({ type: 'gr00t' }), 'gr00t')).toBeNull()
  })
})

describe('withHandoff', () => {
  it('leaves the list alone without a handoff', () => {
    expect(withHandoff([staged, legacy], null)).toEqual({ checkpoints: [staged, legacy], handoffRef: null })
  })

  it('finds a staged output by its manifest digest, whatever ref it was staged under', () => {
    const handoff = { ref: 's3:b/published/pick', digest }

    expect(withHandoff([legacy, staged], handoff)).toEqual({ checkpoints: [legacy, staged], handoffRef: staged.ref })
  })

  it('finds an output without a manifest by its ref', () => {
    expect(withHandoff([staged, legacy], { ref: 'local:old', digest: null }).handoffRef).toBe('local:old')
  })

  it('offers an output inference has not staged yet first, so loading it stages it', () => {
    const { checkpoints, handoffRef } = withHandoff([legacy], { ref: 's3:b/published/new', digest })

    expect(handoffRef).toBe('s3:b/published/new')
    expect(checkpoints[0]).toEqual({
      ref: 's3:b/published/new',
      relative_ref: 's3:b/published/new',
      source: 'training',
      staged: false,
      provenance: null,
    })
    expect(checkpoints.slice(1)).toEqual([legacy])
  })
})

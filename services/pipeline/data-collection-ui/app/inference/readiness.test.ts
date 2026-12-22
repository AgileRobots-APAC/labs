import { describe, expect, it } from 'vitest'

import { inputsLabel, unavailableTopicGroups } from './readiness'

const ready = { ready: true, missing_topics: [], stale_topics: [] }
const blocked = {
  ready: false,
  missing_topics: ['/left/joints', '/right/joints'],
  stale_topics: [['/cam', 1.4]] as [string, number][],
}

describe('unavailableTopicGroups', () => {
  it('groups missing topics before stale ones, with the stale age', () => {
    expect(unavailableTopicGroups(blocked)).toEqual([
      { reason: 'No publisher', topics: ['/left/joints', '/right/joints'] },
      { reason: 'Stale', topics: ['/cam (1.4s)'] },
    ])
  })

  it('leaves out a reason no topic has', () => {
    expect(unavailableTopicGroups({ ...blocked, stale_topics: [] })).toEqual([
      { reason: 'No publisher', topics: ['/left/joints', '/right/joints'] },
    ])
  })

  it('is empty when every input is live', () => {
    expect(unavailableTopicGroups(ready)).toEqual([])
  })

  it('is empty when readiness is unknown', () => {
    expect(unavailableTopicGroups(undefined)).toEqual([])
  })
})

describe('inputsLabel', () => {
  it('says the inputs are ready', () => {
    expect(inputsLabel(ready)).toBe('Inputs ready')
  })

  it('counts missing and stale topics together', () => {
    expect(inputsLabel(blocked)).toBe('3 input topics unavailable')
  })

  it('uses the singular for one topic', () => {
    expect(inputsLabel({ ready: false, missing_topics: ['/cam'], stale_topics: [] })).toBe('1 input topic unavailable')
  })

  it('shows nothing when readiness is unknown', () => {
    expect(inputsLabel(undefined)).toBeNull()
  })
})

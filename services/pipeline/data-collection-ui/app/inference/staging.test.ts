import { describe, expect, it } from 'vitest'

import { stageToPoll } from './staging'

const staging = { type: 'gr00t', ref: 's3:bucket/published/pick', state: 'DOWNLOADING' }

describe('stageToPoll', () => {
  it('keeps polling the stage the operator asked for', () => {
    expect(stageToPoll(staging, { polling: true, selectedType: 'gr00t' })).toBe(staging)
  })

  it('stops once the operator closed the dialog', () => {
    expect(stageToPoll(staging, { polling: false, selectedType: 'gr00t' })).toBeNull()
  })

  it('stops once the picker shows another policy type', () => {
    expect(stageToPoll(staging, { polling: true, selectedType: 'pi0' })).toBeNull()
  })

  it('has nothing to poll without a stage', () => {
    expect(stageToPoll(undefined, { polling: true, selectedType: 'gr00t' })).toBeNull()
  })
})

import { describe, expect, it } from 'vitest'

import { inferenceUseLabel } from './artifacts'

describe('inferenceUseLabel', () => {
  it('ranks loaded over staged over unused', () => {
    expect(inferenceUseLabel({ staged: true, loaded: true })).toBe('Loaded in inference')
    expect(inferenceUseLabel({ staged: true, loaded: false })).toBe('Staged in inference')
    expect(inferenceUseLabel({ staged: false, loaded: false })).toBe('Not in inference')
  })

  it('says unknown rather than unused when inference could not answer', () => {
    expect(inferenceUseLabel(null)).toBe('Unknown')
  })
})

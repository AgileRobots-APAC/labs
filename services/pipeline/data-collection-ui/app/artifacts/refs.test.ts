import { describe, expect, it } from 'vitest'

import { compactRef, shortDigest } from './refs'

const digest = `sha256:${'0123456789ab'.repeat(5)}abcd`

describe('refs', () => {
  it('renders a pinned ref as uri@digest, and an unpinned one as its uri', () => {
    expect(compactRef('local:pick', digest)).toBe(`local:pick@${digest}`)
    expect(compactRef('local:pick', null)).toBe('local:pick')
    expect(compactRef('local:pick', undefined)).toBe('local:pick')
  })

  it('shortens a digest to its first 12 hex characters', () => {
    expect(shortDigest(digest)).toBe('sha256:0123456789ab')
  })
})

import { describe, expect, it } from 'vitest'

import errorDetail from './errors'

describe('errorDetail', () => {
  it('shows the service detail string', () => {
    expect(errorDetail({ code: 'preflight', detail: 'dataset missing' }, 'fallback')).toBe('dataset missing')
  })

  it('flattens a validation detail list into its messages', () => {
    const detail = [
      { loc: ['body', 'output'], msg: 'Field required' },
      { loc: ['body', 'hyperparams', 'steps'], msg: 'Input should be greater than 0' },
    ]

    expect(errorDetail({ code: 'validation', detail }, 'fallback')).toBe(
      'output: Field required; hyperparams.steps: Input should be greater than 0',
    )
  })

  it('falls back when the error carries no detail', () => {
    expect(errorDetail(undefined, 'Submit failed (502)')).toBe('Submit failed (502)')
    expect(errorDetail('Bad Gateway', 'Submit failed (502)')).toBe('Submit failed (502)')
  })
})

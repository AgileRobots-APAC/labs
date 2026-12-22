import { describe, expect, it } from 'vitest'

import type { CompactSubmitJob } from '@/api/training/schemas'

import { parseSubmitBody, type SubmitBody, submitRefusal } from './submission'

const request = { recipe_id: 'gr00t', dataset: 'local:pick', output: 'run', owner: 'ui' } as unknown as CompactSubmitJob

describe('parseSubmitBody', () => {
  it('accepts a preview or submit for a known backend', () => {
    expect(parseSubmitBody({ intent: 'submit', backend: 'aws_batch', request, confirmedCloudSpend: true })).toEqual({
      intent: 'submit',
      backend: 'aws_batch',
      request,
      confirmedCloudSpend: true,
    })
  })

  it('treats a missing confirmation as not confirmed', () => {
    expect(parseSubmitBody({ intent: 'preview', backend: 'local', request })?.confirmedCloudSpend).toBe(false)
  })

  it.each([
    ['a non-object', 'submit'],
    ['an unknown intent', { intent: 'delete', backend: 'local', request }],
    ['an unknown backend', { intent: 'submit', backend: 'gcp', request }],
    ['a missing request', { intent: 'submit', backend: 'local' }],
    [
      'a truthy non-boolean confirmation',
      { intent: 'submit', backend: 'aws_batch', request, confirmedCloudSpend: 'yes' },
    ],
  ])('rejects %s', (_case, body) => {
    expect(parseSubmitBody(body)).toBeNull()
  })
})

describe('submitRefusal', () => {
  const submit: SubmitBody = { intent: 'submit', backend: 'local', request, confirmedCloudSpend: false }

  it('lets a clean local submission through', () => {
    expect(submitRefusal(submit, [])).toBeNull()
  })

  it('refuses while any blocker holds', () => {
    expect(submitRefusal(submit, ['GPU in use: pid 42'])).toBe('Submission refused')
  })

  it('requires the cost confirmation for AWS Batch only', () => {
    expect(submitRefusal({ ...submit, backend: 'aws_batch' }, [])).toBe('Confirm the AWS Batch cost first')
    expect(submitRefusal({ ...submit, backend: 'aws_batch', confirmedCloudSpend: true }, [])).toBeNull()
  })

  it('never refuses a preview, which only reports the blockers', () => {
    expect(submitRefusal({ ...submit, intent: 'preview', backend: 'aws_batch' }, ['off'])).toBeNull()
  })
})

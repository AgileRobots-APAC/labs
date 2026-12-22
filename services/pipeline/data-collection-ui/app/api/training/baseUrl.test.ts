import { describe, expect, it } from 'vitest'

import { trainingBaseUrl } from './baseUrl'

describe('trainingBaseUrl', () => {
  it('targets the co-located service, whatever host the browser named', () => {
    expect(trainingBaseUrl('3103').href).toBe('http://127.0.0.1:3103/')
  })
})

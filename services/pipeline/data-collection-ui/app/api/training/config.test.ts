import { describe, expect, it } from 'vitest'

import { parseTrainingUiConfig } from './config'

describe('parseTrainingUiConfig', () => {
  it('reads the port and the cloud switch from the training block', () => {
    const document = { training: { url: '0.0.0.0:3103', allow_cloud_submit: true } }

    expect(parseTrainingUiConfig(document)).toEqual({ port: '3103', allowCloudSubmit: true })
  })

  it('defaults to the service port with cloud submission off', () => {
    expect(parseTrainingUiConfig({ training: {} })).toEqual({ port: '3003', allowCloudSubmit: false })
  })

  it('keeps cloud submission off unless it is literally true', () => {
    expect(parseTrainingUiConfig({ training: { allow_cloud_submit: 'yes' } }).allowCloudSubmit).toBe(false)
  })

  it('rejects a document without a training block', () => {
    expect(() => parseTrainingUiConfig({ inference: {} })).toThrow('no training block')
    expect(() => parseTrainingUiConfig(null)).toThrow('no training block')
  })

  it('rejects a url without a port', () => {
    expect(() => parseTrainingUiConfig({ training: { url: 'localhost' } })).toThrow('training.url')
  })
})

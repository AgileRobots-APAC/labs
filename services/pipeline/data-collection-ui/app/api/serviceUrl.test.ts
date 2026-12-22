import type { Request as ExpressRequest } from 'express'
import { describe, expect, it } from 'vitest'

import { browserUrl, serviceTarget } from './serviceUrl'

function request(headers: Record<string, string>, host = 'station:5173'): ExpressRequest {
  return {
    get: (name: string) => headers[name.toLowerCase()],
    protocol: 'http',
    host,
  } as unknown as ExpressRequest
}

describe('serviceTarget', () => {
  it('maps a wildcard bind address to loopback', () => {
    expect(serviceTarget({ inference: { url: '0.0.0.0:3004' } }, 'inference', '0.0.0.0:1').href).toBe(
      'http://127.0.0.1:3004/',
    )
    expect(serviceTarget({ inference: { url: '[::]:3004' } }, 'inference', '0.0.0.0:1').href).toBe(
      'http://127.0.0.1:3004/',
    )
  })

  it('keeps a specific bind host', () => {
    expect(serviceTarget({ data_collection: { url: '10.0.0.5:3001' } }, 'data_collection', '0.0.0.0:1').href).toBe(
      'http://10.0.0.5:3001/',
    )
  })

  it('accepts an address with a scheme', () => {
    expect(serviceTarget({ x: { url: 'http://localhost:3002' } }, 'x', '0.0.0.0:1').href).toBe('http://localhost:3002/')
  })

  it('falls back when the section or its url is missing', () => {
    expect(serviceTarget(undefined, 'inference', '0.0.0.0:3004').href).toBe('http://127.0.0.1:3004/')
    expect(serviceTarget({ inference: {} }, 'inference', '0.0.0.0:3004').href).toBe('http://127.0.0.1:3004/')
  })
})

describe('browserUrl', () => {
  const target = new URL('http://127.0.0.1:3001')

  it('uses the host the browser loaded the page from, on the service port', () => {
    expect(browserUrl(request({}), target).href).toBe('http://station:3001/')
  })

  it('follows a reverse proxy', () => {
    const req = request({ 'x-forwarded-proto': 'https', 'x-forwarded-host': 'labs.example' })
    expect(browserUrl(req, target).href).toBe('https://labs.example:3001/')
  })
})

import type { Request as ExpressRequest } from 'express'
import { readFileSync } from 'fs'
import yaml from 'js-yaml'

const WILDCARD_HOSTS = new Set(['0.0.0.0', '[::]'])

/** Where this server reaches a co-located service: its `<section>.url` bind address, wildcards on loopback. */
export function serviceTarget(config: unknown, section: string, fallback: string): URL {
  const block = (config as Record<string, unknown> | null | undefined)?.[section] as Record<string, unknown> | undefined
  const address = typeof block?.url === 'string' ? block.url : fallback
  const url = new URL(address.includes('://') ? address : `http://${address}`)
  if (WILDCARD_HOSTS.has(url.hostname)) url.hostname = '127.0.0.1'
  return url
}

export function loadServiceTarget(configFile: string, section: string, fallback: string): URL {
  try {
    return serviceTarget(yaml.load(readFileSync(configFile, 'utf-8')), section, fallback)
  } catch (error) {
    console.warn(`${section} config ${configFile} unusable, using ${fallback}:`, error)
    return serviceTarget(undefined, section, fallback)
  }
}

/** The service as the browser reaches it: the host it loaded the page from, on the service's port. */
export function browserUrl(req: ExpressRequest, target: URL): URL {
  // Only the browser fetches this URL, so following the request's Host cannot redirect this server
  const protocol = req.get('x-forwarded-proto') ?? req.protocol
  const host = req.get('x-forwarded-host') ?? req.host

  const url = new URL(`${protocol}://${host}`)
  url.port = target.port
  return url
}

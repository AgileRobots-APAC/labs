import { describe, expect, it } from 'vitest'

import { action } from './load'

type Call = { method: string; path: string; body?: unknown; params?: unknown }
type Reply = { data?: unknown; error?: { detail?: string; overridable?: boolean }; response: { status: number } }

const engine = { state: 'PAUSED', policy_type: 'gr00t', checkpoint: 'pick', instruction: '' }
const refused = new TypeError('fetch failed', { cause: { code: 'ECONNREFUSED' } })

function run(replies: Record<string, Reply | Error>, fields: Record<string, string> = {}) {
  const calls: Call[] = []
  const reply = (method: string) => (path: string, init?: { body?: unknown; params?: unknown }) => {
    calls.push({ method, path, body: init?.body, params: init?.params })
    const answer = replies[path]
    return answer instanceof Error ? Promise.reject(answer) : Promise.resolve(answer)
  }
  const form = new FormData()
  form.set('type', 'gr00t')
  form.set('ref', 's3:bucket/published/pick')
  for (const [name, value] of Object.entries(fields)) form.set(name, value)
  const args = {
    request: new Request('http://ui/api/inference/load', { method: 'POST', body: form }),
    context: { INFERENCE_CLIENT: { POST: reply('POST'), GET: reply('GET') } },
  } as unknown as Parameters<typeof action>[0]
  return { calls, result: action(args) as Promise<{ data: unknown; init: { status: number } | null }> }
}

const loadCall = (calls: Call[]) => calls.find((call) => call.path === '/inference/load')

const staged = (state: string, extra: object = {}): Reply => ({
  data: { type: 'gr00t', ref: 's3:bucket/published/pick', state, ...extra },
  response: { status: 200 },
})

describe('inference load action', () => {
  it('returns while the checkpoint is still staging, for the page to poll, without loading', async () => {
    const { calls, result } = run({ '/inference/checkpoints': staged('DOWNLOADING') })

    const { data, init } = await result

    expect(init?.status).toBe(202)
    expect(data).toEqual({
      staging: { type: 'gr00t', ref: 's3:bucket/published/pick', state: 'DOWNLOADING', poll: 'true' },
    })
    expect(calls.map(({ method, path }) => [method, path])).toEqual([['POST', '/inference/checkpoints']])
  })

  it('polls by reading the stage status, never by re-staging', async () => {
    const { calls, result } = run({ '/inference/checkpoints': staged('DOWNLOADING') }, { poll: 'true' })

    const { init } = await result

    expect(init?.status).toBe(202)
    expect(calls).toEqual([
      {
        method: 'GET',
        path: '/inference/checkpoints',
        body: undefined,
        params: { query: { type: 'gr00t', ref: 's3:bucket/published/pick' } },
      },
    ])
  })

  it('stops polling on a failed stage, reporting its reason', async () => {
    const { result } = run(
      { '/inference/checkpoints': staged('ERROR', { message: 'ProfileNotFound' }) },
      { poll: 'true' },
    )

    const { data, init } = await result

    expect(init?.status).toBe(400)
    expect(data).toEqual({ message: 'ProfileNotFound' })
  })

  it('stops polling when inference no longer knows the stage, asking for a new selection', async () => {
    const lost = { error: { detail: 'never staged' }, response: { status: 404 } }
    const { result } = run({ '/inference/checkpoints': lost }, { poll: 'true' })

    const { data, init } = await result

    expect(init?.status).toBe(409)
    expect(data).toEqual({ message: 'Staging s3:bucket/published/pick was interrupted; select the checkpoint again' })
  })

  it('loads the staged relative ref once staging is ready', async () => {
    const { calls, result } = run({
      '/inference/checkpoints': staged('READY', { relative_ref: 's3__bucket__published__pick' }),
      '/inference/load': { data: engine, response: { status: 200 } },
    })

    const { data, init } = await result

    expect(init?.status).toBe(200)
    expect(data).toEqual(engine)
    expect(loadCall(calls)).toMatchObject({ body: { type: 'gr00t', checkpoint: 's3__bucket__published__pick' } })
  })

  it('reports a failed stage with its reason', async () => {
    const { result } = run({ '/inference/checkpoints': staged('ERROR', { message: 'AccessDenied' }) })

    const { data, init } = await result

    expect(init?.status).toBe(400)
    expect(data).toEqual({ message: 'AccessDenied' })
  })

  it('passes an incompatible-checkpoint refusal through with its status', async () => {
    const detail = 'checkpoint is incompatible with gr00t: policy_interface_digest: …'
    const { result } = run({
      '/inference/checkpoints': staged('READY', { relative_ref: 'pick' }),
      '/inference/load': { error: { detail }, response: { status: 409 } },
    })

    const { data, init } = await result

    expect(init?.status).toBe(409)
    expect(data).toEqual({ message: detail })
  })

  it('offers the operator an override when inference says the refusal allows one', async () => {
    const { result } = run({
      '/inference/checkpoints': staged('READY', { relative_ref: 'pick' }),
      '/inference/load': { error: { detail: 'interface differs', overridable: true }, response: { status: 409 } },
    })

    const { data } = await result

    expect(data).toEqual({
      message: 'interface differs',
      override: { type: 'gr00t', ref: 's3:bucket/published/pick', allow_contract_mismatch: 'true' },
    })
  })

  it('forwards the operator override to the load, and keeps it while staging', async () => {
    const override = { allow_contract_mismatch: 'true' }
    const staging = run({ '/inference/checkpoints': staged('DOWNLOADING') }, override)
    expect((await staging.result).data).toEqual({
      staging: {
        type: 'gr00t',
        ref: 's3:bucket/published/pick',
        state: 'DOWNLOADING',
        poll: 'true',
        allow_contract_mismatch: 'true',
      },
    })

    const { calls, result } = run(
      {
        '/inference/checkpoints': staged('READY', { relative_ref: 'pick' }),
        '/inference/load': { data: engine, response: { status: 200 } },
      },
      override,
    )
    await result

    expect(loadCall(calls)).toMatchObject({ body: { allow_contract_mismatch: true } })
  })

  it('never overrides unless the operator asked', async () => {
    const { calls, result } = run({
      '/inference/checkpoints': staged('READY', { relative_ref: 'pick' }),
      '/inference/load': { data: engine, response: { status: 200 } },
    })
    await result

    expect(loadCall(calls)).toMatchObject({ body: { allow_contract_mismatch: false } })
  })

  it('passes the engine refusing to load on a running robot through, for a stage that finished late', async () => {
    const detail = 'load rejected while RUNNING: pause first'
    const { result } = run({
      '/inference/checkpoints': staged('READY', { relative_ref: 'pick' }),
      '/inference/load': { error: { detail }, response: { status: 409 } },
    })

    const { data, init } = await result

    expect(init?.status).toBe(409)
    expect(data).toEqual({ message: detail })
  })

  it('answers 503 instead of crashing when inference is unreachable', async () => {
    const { result } = run({ '/inference/checkpoints': refused })

    const { data, init } = await result

    expect(init?.status).toBe(503)
    expect(data).toEqual({ message: 'The inference service is unreachable' })
  })
})

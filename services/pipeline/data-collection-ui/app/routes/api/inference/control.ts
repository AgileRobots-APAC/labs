import { data } from 'react-router'

import type { Route } from './+types/control'

// Literal paths, not a template: openapi-fetch resolves the response type per path.
const OPERATIONS = {
  start: '/inference/start',
  pause: '/inference/pause',
  reset: '/inference/reset',
  unload: '/inference/unload',
} as const

type Operation = keyof typeof OPERATIONS

function isOperation(value: unknown): value is Operation {
  return typeof value === 'string' && value in OPERATIONS
}

export async function action({ request, context: { INFERENCE_CLIENT: client } }: Route.ActionArgs) {
  const operation = (await request.formData()).get('operation')

  if (!isOperation(operation)) throw new Error(`Unknown operation ${operation} in /api/inference/control`)

  const result = await client.POST(OPERATIONS[operation])
  if (result.error) {
    return data({ message: result.error.detail ?? `${operation} failed` }, { status: result.response.status })
  }
  return data(result.data, { status: 200 })
}

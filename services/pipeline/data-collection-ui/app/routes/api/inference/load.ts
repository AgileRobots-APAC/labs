import { data } from 'react-router'

import { DEFAULT_KWARGS } from '@/api/inference/kwargs'
import orUnreachable from '@/utils/orUnreachable'

import type { Route } from './+types/load'

// An s3: checkpoint downloads for minutes, so the page re-submits until READY
export async function action({ request, context: { INFERENCE_CLIENT: client } }: Route.ActionArgs) {
  const form = await request.formData()
  const type = form.get('type')
  const ref = form.get('ref')
  // An operator override of an interface digest mismatch, for this load only
  const override = form.get('allow_contract_mismatch') === 'true'
  const poll = form.get('poll') === 'true'

  if (typeof type !== 'string' || typeof ref !== 'string') {
    return data({ message: 'type and ref are required' }, { status: 400 })
  }
  return orUnreachable('inference', () => stageAndLoad(client, type, ref, override, poll))
}

async function stageAndLoad(
  client: Route.ActionArgs['context']['INFERENCE_CLIENT'],
  type: string,
  ref: string,
  override: boolean,
  poll: boolean,
) {
  // A poll only reads the status: re-staging would restart a failed stage on every poll and never surface its ERROR
  const staged = poll
    ? await client.GET('/inference/checkpoints', { params: { query: { type, ref } } })
    : await client.POST('/inference/checkpoints', { body: { type, ref } })
  if (poll && staged.response.status === 404) {
    return data({ message: `Staging ${ref} was interrupted; select the checkpoint again` }, { status: 409 })
  }
  if (staged.error || !staged.data) {
    return data({ message: staged.error?.detail ?? `Staging ${ref} failed` }, { status: staged.response.status })
  }

  const status = staged.data
  if (status.state === 'PENDING' || status.state === 'DOWNLOADING') {
    const staging = {
      type,
      ref,
      state: status.state,
      poll: 'true',
      ...(override && { allow_contract_mismatch: 'true' }),
    }
    return data({ staging }, { status: 202 })
  }
  if (status.state !== 'READY' || !status.relative_ref) {
    return data({ message: status.message ?? `Staging ${ref} did not complete` }, { status: 400 })
  }

  // The engine refuses a load unless IDLE or PAUSED, so a stage finishing after the robot started cannot hot-swap it
  const loaded = await client.POST('/inference/load', {
    body: {
      type,
      checkpoint: status.relative_ref,
      kwargs: DEFAULT_KWARGS[type] ?? {},
      allow_contract_mismatch: override,
    },
  })
  if (loaded.error) {
    const message = loaded.error.detail ?? `Loading ${ref} failed`
    const overridable = 'overridable' in loaded.error && loaded.error.overridable && !override
    return data(overridable ? { message, override: { type, ref, allow_contract_mismatch: 'true' } } : { message }, {
      status: loaded.response.status,
    })
  }

  return data(loaded.data, { status: 200 })
}

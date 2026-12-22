import { data } from 'react-router'

import type { Route } from './+types/instruction'

export async function action({ request, context: { INFERENCE_CLIENT: client } }: Route.ActionArgs) {
  const instruction = (await request.formData()).get('instruction')

  if (typeof instruction !== 'string' || instruction.trim() === '') {
    return data({ message: 'instruction is required' }, { status: 400 })
  }

  const result = await client.POST('/inference/instruction', { body: { instruction: instruction.trim() } })
  if (result.error) {
    return data(
      { message: result.error.detail ?? 'Setting the instruction failed' },
      { status: result.response.status },
    )
  }
  return data(result.data, { status: 200 })
}

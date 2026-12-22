import { data } from 'react-router'

import errorDetail from '@/api/training/errors'
import orUnreachable from '@/utils/orUnreachable'

import type { Route } from './+types/model'

export async function action({ request, context: { TRAINING_CLIENT: training } }: Route.ActionArgs) {
  const recipeId = (await request.formData()).get('recipe_id')
  if (typeof recipeId !== 'string') return data({ message: 'recipe_id is required' }, { status: 400 })
  return orUnreachable('training', async () => {
    const result = await training.POST('/training/models/{recipe_id}/stage', {
      params: { path: { recipe_id: recipeId } },
    })
    if (result.error) {
      return data({ message: errorDetail(result.error, 'Staging failed') }, { status: result.response.status })
    }
    return data({ state: result.data.state })
  })
}

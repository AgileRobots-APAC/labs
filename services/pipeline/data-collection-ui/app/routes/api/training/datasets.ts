import errorDetail from '@/api/training/errors'

import type { Route } from './+types/datasets'

const UNAVAILABLE = { datasets: [], unavailable: ['Training service unavailable: datasets not listed'] }

export async function loader({ context: { TRAINING_CLIENT: training } }: Route.LoaderArgs) {
  const result = await training.GET('/training/datasets').catch(() => null)
  if (!result) return UNAVAILABLE
  if (result.error || !result.data) {
    const reason = errorDetail(result.error, `training service answered ${result.response.status}`)
    return { datasets: [], unavailable: [`Datasets not listed: ${reason}`] }
  }
  return result.data
}

// Listing S3 costs a request per staged version, so it runs only when the page asks
export const shouldRevalidate = () => false

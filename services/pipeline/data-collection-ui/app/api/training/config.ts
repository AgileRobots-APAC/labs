export type TrainingUiConfig = { port: string; allowCloudSubmit: boolean }

export function parseTrainingUiConfig(document: unknown): TrainingUiConfig {
  const training = (document as { training?: unknown } | null)?.training
  if (typeof training !== 'object' || training === null) throw new Error('no training block')
  const { url = '127.0.0.1:3003', allow_cloud_submit } = training as { url?: unknown; allow_cloud_submit?: unknown }
  const port = typeof url === 'string' ? url.match(/:(\d+)$/)?.[1] : undefined
  if (!port) throw new Error(`training.url ${String(url)} has no port`)
  return { port, allowCloudSubmit: allow_cloud_submit === true }
}

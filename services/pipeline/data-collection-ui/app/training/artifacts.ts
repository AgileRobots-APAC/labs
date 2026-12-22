import type { InferenceUse } from '@/api/training/schemas'

export function inferenceUseLabel(use: InferenceUse | null | undefined): string {
  if (!use) return 'Unknown'
  if (use.loaded) return 'Loaded in inference'
  return use.staged ? 'Staged in inference' : 'Not in inference'
}

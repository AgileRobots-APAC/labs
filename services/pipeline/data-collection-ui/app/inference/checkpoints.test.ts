import { describe, expect, it } from 'vitest'

import { provenanceLabel } from './checkpoints'

const provenance = {
  job_id: 'job-1',
  dataset_manifest_digest: `sha256:${'d'.repeat(64)}`,
  step: 4000,
  manifest_digest: `sha256:${'1'.repeat(64)}`,
}

describe('provenanceLabel', () => {
  it('names the producing job, its step and the dataset it was trained on', () => {
    expect(provenanceLabel(provenance)).toBe('job-1 · step 4000 · dataset sha256:dddddddddddd')
  })

  it('says when a checkpoint carries no manifest', () => {
    expect(provenanceLabel(null)).toBe('Provenance unknown: no manifest')
    expect(provenanceLabel(undefined)).toBe('Provenance unknown: no manifest')
  })
})

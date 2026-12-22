import type { Provenance } from '@/api/inference/schemas'
import { shortDigest } from '@/artifacts/refs'

export function provenanceLabel(provenance: Provenance | null | undefined): string {
  if (!provenance) return 'Provenance unknown: no manifest'
  const dataset = shortDigest(provenance.dataset_manifest_digest)
  return `${provenance.job_id} · step ${provenance.step} · dataset ${dataset}`
}

import type { AvailableCheckpoint } from '@/api/inference/schemas'

export type Handoff = { ref: string; digest: string | null }

export function handoffLink(policyType: string, output: { uri: string; manifest_digest?: string | null }): string {
  const params = new URLSearchParams({ type: policyType, ref: output.uri })
  if (output.manifest_digest) params.set('digest', output.manifest_digest)
  return `/inference?${params}`
}

// Only for the type it was trained as: another type's picker must not offer it
export function readHandoff(search: URLSearchParams, selectedType: string | null): Handoff | null {
  const ref = search.get('ref')
  if (!ref || selectedType === null || search.get('type') !== selectedType) return null
  return { ref, digest: search.get('digest') }
}

// A staged s3: output is listed under its staging dir, so the digest finds it where the ref cannot
export function withHandoff(
  checkpoints: AvailableCheckpoint[],
  handoff: Handoff | null,
): { checkpoints: AvailableCheckpoint[]; handoffRef: string | null } {
  if (!handoff) return { checkpoints, handoffRef: null }
  const listed =
    (handoff.digest && checkpoints.find((checkpoint) => checkpoint.provenance?.manifest_digest === handoff.digest)) ||
    checkpoints.find((checkpoint) => checkpoint.ref === handoff.ref)
  if (listed) return { checkpoints, handoffRef: listed.ref }
  const unstaged = { ref: handoff.ref, relative_ref: handoff.ref, source: 'training', staged: false, provenance: null }
  return { checkpoints: [unstaged, ...checkpoints], handoffRef: handoff.ref }
}

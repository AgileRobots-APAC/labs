// A ref pinned by its manifest renders as <uri>@sha256:<hex>
export function compactRef(uri: string, digest: string | null | undefined): string {
  return digest ? `${uri}@${digest}` : uri
}

export const shortDigest = (digest: string) => digest.slice(0, 'sha256:'.length + 12)

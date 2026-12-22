type ValidationIssue = { loc?: unknown[]; msg?: string }

// ErrorResponse.detail is a message, or FastAPI's validation list whose `loc` starts with the request part
export default function errorDetail(error: unknown, fallback: string): string {
  if (typeof error !== 'object' || error === null || !('detail' in error)) return fallback
  const { detail } = error
  if (typeof detail === 'string') return detail
  if (!Array.isArray(detail)) return fallback
  return (detail as ValidationIssue[])
    .map(({ loc, msg }) => `${(loc ?? []).slice(1).join('.')}: ${msg ?? 'invalid'}`)
    .join('; ')
}

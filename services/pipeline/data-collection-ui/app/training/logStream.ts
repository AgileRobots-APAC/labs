export type StreamPage = { events: readonly unknown[]; lines: readonly string[]; nextCursor: string | null }
export type StreamPosition = { after: number; cursor: string | null }

export const START: StreamPosition = { after: 0, cursor: null }

export function streamQuery(jobId: string, position: StreamPosition): URLSearchParams {
  const query = new URLSearchParams({ job: jobId, after: String(position.after) })
  if (position.cursor !== null) query.set('cursor', position.cursor)
  return query
}

// The backend owns the cursor; a page without one (no log yet, or logs unavailable) keeps the last
export function advance(position: StreamPosition, page: StreamPage): StreamPosition {
  return { after: position.after + page.events.length, cursor: page.nextCursor ?? position.cursor }
}

export function appendTail<T>(held: T[], added: readonly T[], limit: number): T[] {
  return added.length ? [...held, ...added].slice(-limit) : held
}

const FALLBACK_REFRESH_SECONDS = 5

// Faster than the backend refreshes progress only re-reads what the page already holds
export function streamIntervalMs(
  backends: readonly { name: string; progress_refresh_seconds: number }[] | null,
  backend: string,
): number {
  const seconds = backends?.find((item) => item.name === backend)?.progress_refresh_seconds
  return (seconds ?? FALLBACK_REFRESH_SECONDS) * 1000
}

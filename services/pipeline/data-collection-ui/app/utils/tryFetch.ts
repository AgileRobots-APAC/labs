// A down service degrades its section to an offline notice instead of failing the whole route
export default async function tryFetch<T>(promise: Promise<{ data?: T; error?: unknown }>): Promise<T | null> {
  try {
    const result = await promise
    return result.error ? null : (result.data ?? null)
  } catch {
    return null
  }
}

import type { ProgressEvent } from '@/api/training/schemas'

export type Point = { step: number; loss: number }

export function lossPoints(events: readonly ProgressEvent[], kind: 'step' | 'eval'): Point[] {
  return events.flatMap((event) =>
    event.event === kind && event.loss != null ? [{ step: event.step, loss: event.loss }] : [],
  )
}

// Keeps the last point so the end label stays exact
export function thin(series: Point[], limit: number): Point[] {
  if (series.length <= limit) return series
  const stride = Math.ceil(series.length / limit)
  return series.filter((_, index) => index % stride === 0 || index === series.length - 1)
}

export type Domain = { step: [number, number]; loss: [number, number] }

export function ticks(lo: number, hi: number, count: number): number[] {
  if (hi <= lo) return [lo]
  const raw = (hi - lo) / count
  const magnitude = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 5, 10].map((m) => m * magnitude).find((candidate) => candidate >= raw) ?? raw
  const first = Math.ceil(lo / step)
  // Rounded so float drift (0.30000000000000004) never reaches a label
  return Array.from({ length: Math.floor(hi / step) - first + 1 }, (_, index) =>
    Number(((first + index) * step).toPrecision(12)),
  )
}

// Starts once the loss is within 10% of its range above the minimum, so the initial drop stops setting the scale
export function zoomDomain(train: readonly Point[], evaluation: readonly Point[]): Domain | null {
  const reference = train.length > 0 ? train : evaluation
  if (reference.length === 0) return null
  const losses = reference.map((point) => point.loss)
  const lowest = Math.min(...losses)
  const threshold = lowest + 0.1 * (Math.max(...losses) - lowest)
  const start = reference.find((point) => point.loss <= threshold)!.step
  const visible = [...train, ...evaluation].filter((point) => point.step >= start)
  const end = Math.max(...visible.map((point) => point.step))
  if (end <= start) return null
  const low = Math.min(...visible.map((point) => point.loss))
  const high = Math.max(...visible.map((point) => point.loss))
  const pad = (high - low) * 0.05 || Math.abs(high) * 0.05 || 1
  return { step: [start, end], loss: [low - pad, high + pad] }
}

export function nearestAtOrBefore(series: readonly Point[], step: number): Point | null {
  let found: Point | null = null
  for (const point of series) {
    if (point.step > step) break
    found = point
  }
  return found
}

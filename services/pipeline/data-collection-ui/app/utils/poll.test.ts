import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import poll from './poll'

function page(visible: boolean) {
  const listeners = new Set<() => void>()
  return {
    visible: () => visible,
    onVisibilityChange: (listener: () => void) => {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
    show() {
      visible = true
      listeners.forEach((listener) => listener())
    },
    hide() {
      visible = false
      listeners.forEach((listener) => listener())
    },
    listeners,
  }
}

describe('poll', () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  it('ticks at once, then once per interval after each tick settles', async () => {
    const tick = vi.fn(async () => {})
    poll(tick, { intervalMs: 1000, ...page(true) })

    await vi.advanceTimersByTimeAsync(0)
    expect(tick).toHaveBeenCalledTimes(1)
    await vi.advanceTimersByTimeAsync(2999)
    expect(tick).toHaveBeenCalledTimes(3)
  })

  it('keeps going after a failed tick', async () => {
    const tick = vi.fn(async () => {
      throw new Error('offline')
    })
    poll(tick, { intervalMs: 1000, ...page(true) })

    await vi.advanceTimersByTimeAsync(1000)
    expect(tick).toHaveBeenCalledTimes(2)
  })

  it('pauses while the page is hidden and catches up the moment it shows', async () => {
    const tick = vi.fn(async () => {})
    const visibility = page(true)
    poll(tick, { intervalMs: 1000, ...visibility })
    await vi.advanceTimersByTimeAsync(0)

    visibility.hide()
    await vi.advanceTimersByTimeAsync(10_000)
    expect(tick).toHaveBeenCalledTimes(1)

    visibility.show()
    await vi.advanceTimersByTimeAsync(0)
    expect(tick).toHaveBeenCalledTimes(2)
  })

  it('waits for a page opened in the background to show', async () => {
    const tick = vi.fn(async () => {})
    const visibility = page(false)
    poll(tick, { intervalMs: 1000, ...visibility })

    await vi.advanceTimersByTimeAsync(5000)
    expect(tick).not.toHaveBeenCalled()
    visibility.show()
    await vi.advanceTimersByTimeAsync(0)
    expect(tick).toHaveBeenCalledTimes(1)
  })

  it('never runs two ticks at once when the page shows mid-tick', async () => {
    let settle = () => {}
    const tick = vi.fn(() => new Promise<void>((resolve) => (settle = resolve)))
    const visibility = page(true)
    poll(tick, { intervalMs: 1000, ...visibility })

    visibility.hide()
    visibility.show()
    expect(tick).toHaveBeenCalledTimes(1)
    settle()
    await vi.advanceTimersByTimeAsync(1000)
    expect(tick).toHaveBeenCalledTimes(2)
  })

  it('stops for good and lets go of the visibility listener', async () => {
    const tick = vi.fn(async () => {})
    const visibility = page(true)
    const stop = poll(tick, { intervalMs: 1000, ...visibility })
    await vi.advanceTimersByTimeAsync(0)

    stop()
    visibility.show()
    await vi.advanceTimersByTimeAsync(5000)
    expect(tick).toHaveBeenCalledTimes(1)
    expect(visibility.listeners.size).toBe(0)
  })
})

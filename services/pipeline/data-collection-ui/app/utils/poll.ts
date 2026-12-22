type PollOptions = {
  intervalMs: number
  visible: () => boolean
  onVisibilityChange: (listener: () => void) => () => void
}

// Nobody reads a hidden tab, so it stops scheduling there and ticks at once when shown again
export default function poll(tick: () => Promise<void>, { intervalMs, visible, onVisibilityChange }: PollOptions) {
  let stopped = false
  let running = false
  let timer: ReturnType<typeof setTimeout> | undefined

  const run = async () => {
    clearTimeout(timer)
    if (stopped || running || !visible()) return
    running = true
    try {
      await tick()
    } catch {
      // A failed tick is retried at the next interval
    } finally {
      running = false
    }
    if (!stopped && visible()) timer = setTimeout(run, intervalMs)
  }

  const unsubscribe = onVisibilityChange(() => void run())
  void run()
  return () => {
    stopped = true
    clearTimeout(timer)
    unsubscribe()
  }
}

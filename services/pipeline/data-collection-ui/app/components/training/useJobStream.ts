import { useEffect, useRef, useState } from 'react'

import type { ProgressEvent } from '@/api/training/schemas'
import { advance, appendTail, START, type StreamPage, streamQuery } from '@/training/logStream'
import poll from '@/utils/poll'

const LOG_TAIL_LINES = 500

type StreamResponse = StreamPage & { events: ProgressEvent[]; lines: string[]; logsUnavailable: boolean }

const documentVisibility = {
  visible: () => document.visibilityState === 'visible',
  onVisibilityChange: (listener: () => void) => {
    document.addEventListener('visibilitychange', listener)
    return () => document.removeEventListener('visibilitychange', listener)
  },
}

export default function useJobStream(jobId: string, live: boolean, intervalMs: number) {
  const [events, setEvents] = useState<ProgressEvent[]>([])
  const [lines, setLines] = useState<string[]>([])
  const [logsUnavailable, setLogsUnavailable] = useState(false)
  const position = useRef(START)

  useEffect(() => {
    position.current = START
    setEvents([])
    setLines([])
    setLogsUnavailable(false)
  }, [jobId])

  useEffect(() => {
    let cancelled = false
    const tick = async () => {
      const response = await fetch(`/api/training/stream?${streamQuery(jobId, position.current)}`)
      if (!response.ok || cancelled) return
      const page = (await response.json()) as StreamResponse
      if (cancelled) return
      position.current = advance(position.current, page)
      setLogsUnavailable(page.logsUnavailable)
      setEvents((held) => appendTail(held, page.events, Infinity))
      setLines((held) => appendTail(held, page.lines, LOG_TAIL_LINES))
    }

    // A settled job needs one last read, not a poll
    if (!live) {
      void tick().catch(() => {})
      return () => {
        cancelled = true
      }
    }
    const stop = poll(tick, { intervalMs, ...documentVisibility })
    return () => {
      cancelled = true
      stop()
    }
  }, [jobId, live, intervalMs])

  return { events, lines, logsUnavailable }
}

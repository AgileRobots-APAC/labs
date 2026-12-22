import type { JobState } from '@/api/training/schemas'

// Mirrors training/domain/lifecycle.py; a retry moves PUBLISH_FAILED back to PUBLISHING
const TERMINAL_STATES: readonly JobState[] = ['SUCCEEDED', 'FAILED', 'CANCELLED', 'PUBLISH_FAILED', 'UNKNOWN']

export const isLive = (state: JobState) => !TERMINAL_STATES.includes(state)

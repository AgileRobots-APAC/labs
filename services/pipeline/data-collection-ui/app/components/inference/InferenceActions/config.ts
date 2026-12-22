import { House, LoaderCircle, Pause, Play, Power } from 'lucide-react'
import type { SubmitOptions } from 'react-router'

import type { ButtonPlacement, ButtonSet } from './types'

export const KEYBOARD_CONFIG: Partial<Record<string, ButtonPlacement>> = {
  a: 'left',
  b: 'middle',
  c: 'right',
}

const CONTROL: SubmitOptions = { action: '/api/inference/control', method: 'post' }

const START = {
  label: 'Start',
  Icon: Play,
  type: 'primary',
  disabled: false,
  options: CONTROL,
  payload: { operation: 'start' },
  confirm: 'Starting hands the robot to the policy and it will move immediately.',
} as const

const PAUSE = {
  label: 'Pause',
  Icon: Pause,
  type: 'negative',
  disabled: false,
  options: CONTROL,
  payload: { operation: 'pause' },
} as const

const RESET = {
  label: 'Reset to home',
  Icon: House,
  type: 'default',
  disabled: false,
  options: CONTROL,
  payload: { operation: 'reset' },
  confirm: 'Reset moves the robot to its home pose, then leaves the engine paused.',
} as const

const UNLOAD = {
  label: 'Unload',
  Icon: Power,
  type: 'default',
  disabled: false,
  options: CONTROL,
  payload: { operation: 'unload' },
} as const

const IDLE_BUTTONS = {
  left: { label: 'Start', Icon: Play, type: 'default', disabled: true },
  middle: { label: 'Reset to home', Icon: House, type: 'default', disabled: true },
  right: { label: 'Unload', Icon: Power, type: 'default', disabled: true },
} as const satisfies ButtonSet

const LOADING_BUTTONS = {
  left: { label: 'Loading...', Icon: LoaderCircle, type: 'default', disabled: true },
  middle: { label: 'Reset to home', Icon: House, type: 'default', disabled: true },
  right: { label: 'Unload', Icon: Power, type: 'default', disabled: true },
} as const satisfies ButtonSet

const PAUSED_NOT_READY_BUTTONS = {
  left: { label: 'Start', Icon: Play, type: 'default', disabled: true },
  middle: RESET,
  right: UNLOAD,
} as const satisfies ButtonSet

const PAUSED_READY_BUTTONS = {
  left: START,
  middle: RESET,
  right: UNLOAD,
} as const satisfies ButtonSet

const STARTING_BUTTONS = {
  left: PAUSE,
  middle: { label: 'Reset to home', Icon: House, type: 'default', disabled: true },
  right: { label: 'Unload', Icon: Power, type: 'default', disabled: true },
} as const satisfies ButtonSet

const RUNNING_BUTTONS = {
  left: PAUSE,
  middle: RESET,
  right: { label: 'Unload', Icon: Power, type: 'default', disabled: true },
} as const satisfies ButtonSet

const RESETTING_BUTTONS = {
  left: PAUSE,
  middle: { label: 'Resetting...', Icon: LoaderCircle, type: 'default', disabled: true },
  right: { label: 'Unload', Icon: Power, type: 'default', disabled: true },
} as const satisfies ButtonSet

export function getButtonActions(state: string, ready: boolean): ButtonSet {
  if (state === 'LOADING') return LOADING_BUTTONS
  if (state === 'STARTING') return STARTING_BUTTONS
  if (state === 'RESETTING') return RESETTING_BUTTONS
  if (state === 'RUNNING') return RUNNING_BUTTONS
  if (state === 'PAUSED') return ready ? PAUSED_READY_BUTTONS : PAUSED_NOT_READY_BUTTONS
  return IDLE_BUTTONS
}

/** Pause is the operator's stop; it stays reachable in every state that can command the robot. */
export function canPause(state: string): boolean {
  return state === 'RUNNING' || state === 'STARTING' || state === 'RESETTING'
}

export const PAUSE_PAYLOAD = PAUSE.payload
export const PAUSE_OPTIONS = CONTROL

import { describe, expect, it } from 'vitest'

import { canPause, getButtonActions } from './config'

const STATES = ['IDLE', 'LOADING', 'PAUSED', 'STARTING', 'RUNNING', 'RESETTING']

describe('inference buttons', () => {
  it('offers an enabled Pause in every state that can command the robot', () => {
    for (const state of STATES.filter(canPause)) {
      const pause = Object.values(getButtonActions(state, true)).find(
        (action) => !action.disabled && action.payload.operation === 'pause',
      )
      expect(pause, state).toBeDefined()
    }
  })

  it('treats the move to the start pose as stoppable', () => {
    expect(canPause('STARTING')).toBe(true)
  })
})

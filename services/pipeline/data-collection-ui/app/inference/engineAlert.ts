import type { PolicyReadiness } from '@/api/inference/schemas'

import { inputsLabel } from './readiness'

type EngineAlertInput = {
  state: string
  ready: boolean
  inputs?: PolicyReadiness
  offline?: boolean
  pauseReason?: string | null
}

export function engineAlert({ state, ready, inputs, offline, pauseReason }: EngineAlertInput): string | null {
  if (offline) return 'The inference service is unreachable. Start it to control a policy.'
  if (state === 'IDLE') return 'Select a model and a checkpoint, then load it.'
  if (state === 'LOADING') return 'Loading the policy. Please wait...'
  if (state === 'STARTING') return 'Acquiring the controller, then moving to the start pose. Pause to cancel.'
  if (state === 'RESETTING') return 'Moving the robot to its home pose. Pause to stop it.'
  if (state === 'RUNNING') return 'The policy is commanding the robot. Pause to stop it.'
  // The reason outlives a brief input stall, after which live readiness alone would read as ready
  if (state === 'PAUSED' && pauseReason) return `Paused automatically: ${pauseReason}. Fix the cause, then start again.`
  if (state === 'PAUSED' && !ready)
    return `${inputsLabel(inputs) ?? 'Input topic readiness unknown'}. Change model lists them.`
  if (state === 'PAUSED') return 'Ready to start. The robot will move once started.'
  return null
}

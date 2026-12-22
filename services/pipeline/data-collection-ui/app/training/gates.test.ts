import { describe, expect, it } from 'vitest'

import { cloudSubmitBlockers, localSubmitBlockers, localSubmitWarnings, type StationReport, stationState } from './gates'

const unloaded = { policy_type: null, checkpoint: null }

const idle: StationReport = {
  checks: [
    { name: 'docker_access', status: 'PASS', evidence: ['27.0'] },
    { name: 'gpu_consumers', status: 'PASS', evidence: ['none observed'] },
    { name: 'training_containers', status: 'PASS', evidence: ['none observed'] },
  ],
}

function withCheck(name: string, status: 'PASS' | 'WARN' | 'FAIL', evidence: string): StationReport {
  return { checks: idle.checks.map((check) => (check.name === name ? { name, status, evidence: [evidence] } : check)) }
}

describe('localSubmitBlockers', () => {
  it('passes an idle station whose inference engine holds no policy', () => {
    expect(localSubmitBlockers(unloaded, idle)).toEqual([])
  })

  it('fails closed when inference is unreachable', () => {
    expect(localSubmitBlockers(null, idle)).toEqual(['Cannot verify inference holds no policy: inference unreachable'])
  })

  it('blocks while inference holds a policy', () => {
    const [blocker] = localSubmitBlockers({ policy_type: 'gr00t', checkpoint: 'local:pick-v1' }, idle)

    expect(blocker).toContain('gr00t local:pick-v1')
  })

  it('fails closed when the station check is unavailable', () => {
    expect(localSubmitBlockers(unloaded, null)).toEqual([
      'Cannot verify the station is idle: the training station check is unavailable',
    ])
  })

  it('fails closed when the report lacks an idle check', () => {
    const report = { checks: idle.checks.filter((check) => check.name !== 'training_containers') }

    expect(localSubmitBlockers(unloaded, report)).toEqual([
      'Cannot verify the station is idle (training_containers): not reported',
    ])
  })

  it('names what holds the GPU or another trainer', () => {
    const busyGpu = withCheck('gpu_consumers', 'WARN', 'pid 42 python 20 GiB')
    expect(localSubmitBlockers(unloaded, busyGpu)).toEqual([])
    expect(localSubmitWarnings(busyGpu)).toEqual(['GPU in use: pid 42 python 20 GiB'])
    expect(localSubmitBlockers(unloaded, withCheck('training_containers', 'WARN', 'job-a'))).toEqual([
      'Another training container is running: job-a',
    ])
    expect(localSubmitBlockers(unloaded, withCheck('gpu_consumers', 'FAIL', 'nvidia-smi missing'))).toEqual([
      'Cannot verify the station is idle (gpu_consumers): nvidia-smi missing',
    ])
  })

  it('ignores checks that do not decide whether the GPU is free', () => {
    expect(localSubmitBlockers(unloaded, withCheck('docker_access', 'FAIL', 'socket denied'))).toEqual([])
  })
})

describe('stationState', () => {
  it('agrees with the gate', () => {
    expect(stationState(idle)).toBe('Idle')
    expect(stationState(withCheck('gpu_consumers', 'WARN', 'pid 42'))).toBe('In use')
    expect(stationState(withCheck('training_containers', 'FAIL', 'docker ps failed'))).toBe('Not verified')
    expect(stationState({ checks: [] })).toBe('Not verified')
    expect(stationState(null)).toBe('Not verified')
  })
})

describe('cloudSubmitBlockers', () => {
  it('blocks unless the deployment allows cloud submission', () => {
    expect(cloudSubmitBlockers(true)).toEqual([])
    expect(cloudSubmitBlockers(false)).toEqual([
      'AWS Batch submission is off: set training.allow_cloud_submit in config_training.yml',
    ])
  })
})

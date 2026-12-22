// Structural shapes the service's DoctorReport and inference EngineStatus satisfy
export type StationCheck = { name: string; status: 'PASS' | 'WARN' | 'FAIL'; evidence: readonly string[] }
export type StationReport = { checks: readonly StationCheck[] }
export type InferenceStatus = { policy_type?: string | null; checkpoint?: string | null }

// The doctor checks that decide whether the GPU is free, named as training/application/doctor.py does
const IDLE_CHECKS = ['gpu_consumers', 'training_containers'] as const

function checkBlocker(name: (typeof IDLE_CHECKS)[number], check: StationCheck | undefined): string | null {
  if (!check) return `Cannot verify the station is idle (${name}): not reported`
  const evidence = check.evidence.join('; ')
  if (check.status === 'FAIL') return `Cannot verify the station is idle (${name}): ${evidence}`
  if (check.status === 'PASS') return null
  return name === 'gpu_consumers' ? null : `Another training container is running: ${evidence}`
}

// Other GPU users (e.g. a running simulator) may leave enough memory, so they warn rather than block
function gpuWarning(station: StationReport | null): string[] {
  const check = station?.checks.find((c) => c.name === 'gpu_consumers')
  return check?.status === 'WARN' ? [`GPU in use: ${check.evidence.join('; ')}`] : []
}

function stationBlockers(station: StationReport | null): string[] {
  if (station === null) return ['Cannot verify the station is idle: the training station check is unavailable']
  return IDLE_CHECKS.flatMap(
    (name) =>
      checkBlocker(
        name,
        station.checks.find((check) => check.name === name),
      ) ?? [],
  )
}

function inferenceBlockers(inference: InferenceStatus | null): string[] {
  if (inference === null) return ['Cannot verify inference holds no policy: inference unreachable']
  if (!inference.policy_type) return []
  return [
    `Inference has ${inference.policy_type} ${inference.checkpoint ?? ''} loaded: unload it on the Inference page`,
  ]
}

// A snapshot, not a lease: it narrows the race with other GPU users without closing it
export function localSubmitBlockers(inference: InferenceStatus | null, station: StationReport | null): string[] {
  return [...inferenceBlockers(inference), ...stationBlockers(station)]
}

export function localSubmitWarnings(station: StationReport | null): string[] {
  return gpuWarning(station)
}

export function cloudSubmitBlockers(allowCloudSubmit: boolean): string[] {
  return allowCloudSubmit ? [] : ['AWS Batch submission is off: set training.allow_cloud_submit in config_training.yml']
}

export function stationState(station: StationReport | null): 'Idle' | 'In use' | 'Not verified' {
  if (station === null) return 'Not verified'
  const checks = IDLE_CHECKS.map((name) => station.checks.find((check) => check.name === name))
  if (checks.some((check) => !check || check.status === 'FAIL')) return 'Not verified'
  return checks.some((check) => check?.status === 'WARN') ? 'In use' : 'Idle'
}

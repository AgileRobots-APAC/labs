import type { HealthReport } from '@/api/training/schemas'

export type ServiceStatus = 'online' | 'offline' | 'unauthorized' | 'failing'

export function serviceStatus(jobsHttpStatus: number | null): ServiceStatus {
  if (jobsHttpStatus === null) return 'offline'
  if (jobsHttpStatus === 401) return 'unauthorized'
  return jobsHttpStatus < 400 ? 'online' : 'failing'
}

const LABEL = { offline: 'Offline', unauthorized: 'Unauthorized', failing: 'Error' } as const

export function serviceLabel(status: ServiceStatus, health: Pick<HealthReport, 'status'> | null): string {
  if (status !== 'online') return LABEL[status]
  return health?.status === 'degraded' ? 'Degraded' : 'Online'
}

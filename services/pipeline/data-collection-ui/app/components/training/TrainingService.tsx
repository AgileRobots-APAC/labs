import type { DoctorReport, HealthReport } from '@/api/training/schemas'
import Alert, { type AlertSeverity } from '@/components/Alert'
import Container from '@/components/Container'
import Separator from '@/components/Container/Separator'
import { stationState } from '@/training/gates'
import { serviceLabel, type ServiceStatus } from '@/training/service'

type TrainingServiceProps = {
  status: ServiceStatus
  health: HealthReport | null
  station: DoctorReport | null
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <>
      <Separator />
      <div className='fullbleed padding flex flex-row justify-between gap-3'>
        <span className='text text-franka-blue-200 shrink-0'>{label}</span>
        <span className='text truncate'>{value}</span>
      </div>
    </>
  )
}

const CHECK_NAME: Record<string, string> = {
  docker_access: 'Docker',
  gpu_consumers: 'GPU check',
  training_containers: 'Training containers',
  datasets_root: 'Datasets folder',
  artifacts_root: 'Checkpoints folder',
  memory_limit: 'Training memory limit',
}

type Hint = { text: string; severity: AlertSeverity }

function hint(status: ServiceStatus, health: HealthReport | null, station: DoctorReport | null): Hint[] {
  if (status === 'offline')
    return [{ text: 'The training service is unreachable. Start the deployment with task start.', severity: 'error' }]
  if (status === 'unauthorized')
    return [{ text: 'The UI holds no valid training token. Restart with task start to create one.', severity: 'error' }]
  if (status === 'failing')
    return [{ text: 'The training service failed to list jobs. Check its logs.', severity: 'error' }]
  const findings = (station?.checks ?? [])
    .filter((check) => check.status !== 'PASS')
    .map(
      (check): Hint => ({
        text: `${CHECK_NAME[check.name] ?? check.name}: ${check.evidence.join('; ')}`,
        severity: check.status === 'FAIL' ? 'error' : 'warning',
      }),
    )
  const reasons = (health?.status === 'degraded' ? health.reasons : []).map(
    (text): Hint => ({ text, severity: 'warning' }),
  )
  return [...reasons, ...findings]
}

// Station findings are advisory here; the submit action enforces them for local jobs
export default function TrainingService({ status, health, station }: TrainingServiceProps) {
  const expiry = health?.credentials?.expires_at
  const hints = hint(status, health, station)
  return (
    <Container spacing='compact' title='Training service'>
      <Row label='Service' value={serviceLabel(status, health)} />
      {status === 'online' && <Row label='Station' value={stationState(station)} />}
      {expiry && <Row label='AWS credentials' value={`expire ${new Date(expiry).toLocaleString()}`} />}
      {hints.length > 0 && <Separator />}
      {hints.map(({ text, severity }) => (
        <Alert key={text} severity={severity}>
          {text}
        </Alert>
      ))}
    </Container>
  )
}

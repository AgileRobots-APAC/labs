import type { PolicyReadiness } from '@/api/inference/schemas'
import Alert from '@/components/Alert'
import Container from '@/components/Container'
import Separator from '@/components/Container/Separator'
import { engineAlert } from '@/inference/engineAlert'

type EngineStateProps = {
  state: string
  policyType?: string | null
  checkpoint?: string | null
  ready: boolean
  inputs?: PolicyReadiness
  offline?: boolean
  pauseReason?: string | null
}

function getLabel(state: string): string {
  return state.charAt(0).toUpperCase() + state.slice(1).toLowerCase()
}

export default function EngineState({
  state,
  policyType,
  checkpoint,
  ready,
  inputs,
  offline,
  pauseReason,
}: EngineStateProps) {
  const alert = engineAlert({ state, ready, inputs, offline, pauseReason })

  return (
    <Container spacing='compact' title='Inference engine'>
      <Separator />
      <div className='fullbleed padding flex flex-row justify-between'>
        <span className='text text-franka-blue-200'>Engine</span>
        <span className='text'>{getLabel(state)}</span>
      </div>
      <Separator />
      <div className='fullbleed padding flex flex-row justify-between gap-3'>
        <span className='text text-franka-blue-200 shrink-0'>Policy</span>
        <span className='text truncate' title={checkpoint ?? undefined}>
          {policyType ? `${policyType} — ${checkpoint}` : 'None loaded'}
        </span>
      </div>
      {alert && (
        <>
          <Separator />
          <Alert>{alert}</Alert>
        </>
      )}
    </Container>
  )
}

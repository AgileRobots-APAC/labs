import { useEffect, useRef } from 'react'

import type { AvailableCheckpoint, PolicyInfo, PolicyReadiness } from '@/api/inference/schemas'
import Container from '@/components/Container'

import SelectModelDialog from './SelectModelDialog'

type ModelSelectProps = {
  policies: PolicyInfo[]
  selectedType: string | null
  checkpoints: AvailableCheckpoint[]
  readiness: Record<string, PolicyReadiness>
  activePolicyType?: string | null
  activeCheckpoint?: string | null
  handoffRef?: string | null
  locked: boolean
}

export default function ModelSelect({
  policies,
  selectedType,
  checkpoints,
  readiness,
  activePolicyType,
  activeCheckpoint,
  handoffRef,
  locked,
}: ModelSelectProps) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const openedFor = useRef<string | null>(null)

  // Arriving from a training job's "Load in inference" opens the picker on its output, once: the ref stays in the
  // URL, so a later unlock (pausing a running policy) must not reopen it
  useEffect(() => {
    if (!handoffRef || locked || openedFor.current === handoffRef) return
    openedFor.current = handoffRef
    if (!dialogRef.current?.open) dialogRef.current?.showModal()
  }, [handoffRef, locked])

  return (
    <Container inline spacing='compact' title='Model'>
      <div className='w-full' />
      <span className='text shrink-0 leading-none'>
        {activeCheckpoint ? `${activePolicyType} — ${activeCheckpoint}` : 'No policy loaded'}
      </span>
      <div className='w-full' />
      <button
        onClick={() => dialogRef.current?.showModal()}
        className='action keyboard-focus disabled:text-adriatic-200 h-full w-fit shrink-0 cursor-pointer rounded-sm px-2 py-1 disabled:cursor-not-allowed'
        disabled={locked || policies.length === 0}
      >
        Change model
      </button>
      <SelectModelDialog
        dialogRef={dialogRef}
        policies={policies}
        selectedType={selectedType}
        checkpoints={checkpoints}
        readiness={readiness}
        activeCheckpoint={activeCheckpoint}
        handoffRef={handoffRef}
        locked={locked}
      />
    </Container>
  )
}

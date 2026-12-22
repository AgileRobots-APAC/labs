import clsx from 'clsx'
import { TriangleAlert, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { NavLink, useFetcher } from 'react-router'

import type { AvailableCheckpoint, PolicyInfo, PolicyReadiness } from '@/api/inference/schemas'
import Alert from '@/components/Alert'
import Button from '@/components/Button'
import Container from '@/components/Container'
import { useToast } from '@/components/Toasts'
import { provenanceLabel } from '@/inference/checkpoints'
import { inputsLabel, unavailableTopicGroups } from '@/inference/readiness'
import { stageToPoll } from '@/inference/staging'

// The stage state changes per download phase, not per byte, so a slow poll shows everything there is
const STAGE_POLL_MS = 2000

type LoadRequest = { type: string; ref: string; allow_contract_mismatch?: string }
type LoadResult = { message?: string; staging?: LoadRequest & { state: string }; override?: LoadRequest }

type SelectModelDialogProps = {
  policies: PolicyInfo[]
  selectedType: string | null
  checkpoints: AvailableCheckpoint[]
  readiness: Record<string, PolicyReadiness>
  activeCheckpoint?: string | null
  handoffRef?: string | null
  locked: boolean
  dialogRef?: React.RefObject<HTMLDialogElement | null>
}

export default function SelectModelDialog({
  policies,
  selectedType,
  checkpoints,
  readiness,
  activeCheckpoint,
  handoffRef,
  locked,
  dialogRef,
}: SelectModelDialogProps) {
  const fetcher = useFetcher<LoadResult>()
  const toast = useToast()
  const [polling, setPolling] = useState(false)
  const idle = fetcher.state === 'idle'
  const staging = idle ? stageToPoll(fetcher.data?.staging, { polling, selectedType }) : null
  const override = idle ? fetcher.data?.override : undefined
  // locked: the engine is loading or running, which this page's own fetcher does not see after a reload
  const isBusy = !idle || staging !== null || locked
  // the fetcher object is rebuilt on renders, and the page re-renders on every poll; submit is stable
  const { submit } = fetcher
  const unavailable = unavailableTopicGroups(selectedType ? readiness[selectedType] : undefined)

  useEffect(() => {
    if (fetcher.state !== 'idle' || !fetcher.data) return
    const { message, override } = fetcher.data
    if (fetcher.data.staging) {
      if (!staging) return
      const timer = setTimeout(
        () => void submit(staging, { method: 'post', action: '/api/inference/load' }),
        STAGE_POLL_MS,
      )
      return () => clearTimeout(timer)
    }
    // The dialog closes on submit, so an overridable refusal reopens it next to the override it offers
    if (override) {
      if (!dialogRef?.current?.open) dialogRef?.current?.showModal()
      return
    }
    if (message) toast.show(message, { variant: 'error' })
  }, [submit, fetcher.state, fetcher.data, staging, dialogRef, toast])

  return (
    <dialog className='sidebar-menu' ref={dialogRef}>
      <Container spacing='compact' title='Change model'>
        <button
          aria-label='close'
          onClick={() => dialogRef?.current?.close()}
          className='fullbleed-t fullbleed-r keyboard-focus absolute cursor-pointer rounded-sm'
        >
          <X className='stroke-franka-blue-600 h-6 w-6' />
        </button>
        <div className='flex flex-row flex-wrap gap-2'>
          {policies.map(({ type, control_rate_hz }) => (
            <NavLink
              key={type}
              to={`/inference?type=${encodeURIComponent(type)}`}
              onClick={(event) => {
                if (isBusy) return event.preventDefault()
                setPolling(false)
              }}
              aria-disabled={isBusy}
              tabIndex={isBusy ? -1 : undefined}
              className={clsx(
                isBusy && 'pointer-events-none opacity-50',
                'keyboard-focus flex cursor-pointer flex-col rounded-sm border-l-6 border-solid p-4 pl-[18px] text-left transition-colors',
                type !== selectedType && 'border-pastel-grey-100 bg-pastel-grey-100 hover:bg-transparent',
                type === selectedType && 'border-deep-sky bg-transparent',
              )}
            >
              <span className='header'>{type}</span>
              <span className='text'>{control_rate_hz} Hz</span>
              <span className={clsx('text flex items-center gap-1', readiness[type]?.ready && 'text-franka-blue-200')}>
                {readiness[type]?.ready === false && (
                  <TriangleAlert className='stroke-critical-peach-600 h-4 w-4 shrink-0' />
                )}
                {inputsLabel(readiness[type])}
              </span>
            </NavLink>
          ))}
        </div>
        {unavailable.length > 0 && (
          <Alert severity='warning' multiline>
            This model can&apos;t load or start until these input topics publish.
            {/* Capped so a long list never pushes the checkpoints out of view */}
            <span className='block max-h-40 overflow-auto'>
              {unavailable.map(({ reason, topics }) => (
                <span key={reason} className='mt-1 block'>
                  <span className='block font-bold'>{reason}:</span>
                  {topics.map((topic) => (
                    <span key={topic} className='block break-all'>
                      {topic}
                    </span>
                  ))}
                </span>
              ))}
            </span>
          </Alert>
        )}
        {override && (
          <div className='flex flex-col items-start gap-2'>
            <Alert>{fetcher.data?.message}</Alert>
            <Button
              variant='negative'
              type='button'
              onClick={() => {
                setPolling(true)
                dialogRef?.current?.close()
                void submit(override, { method: 'post', action: '/api/inference/load' })
              }}
            >
              Load anyway
            </Button>
          </div>
        )}
        <fetcher.Form
          className='screen:gap-3 flex flex-col content-start items-start gap-2 overflow-auto'
          method='post'
          action='/api/inference/load'
          onSubmit={() => {
            setPolling(true)
            dialogRef?.current?.close()
          }}
        >
          <input type='hidden' name='type' value={selectedType ?? ''} />
          {checkpoints.length === 0 && (
            <span className='text'>No checkpoints found for this model under the shared checkpoints store.</span>
          )}
          {checkpoints.map(({ ref, relative_ref, provenance }) => {
            const highlighted = relative_ref === activeCheckpoint || ref === handoffRef
            return (
              <div key={ref} className='flex w-full flex-col items-start gap-1'>
                <button
                  className={clsx(
                    'keyboard-focus flex w-full flex-col content-start items-start rounded-sm border-l-6 border-solid p-4 pl-[18px] text-left transition-colors',
                    isBusy ? 'cursor-not-allowed opacity-50' : 'cursor-pointer',
                    !highlighted && 'border-pastel-grey-100 bg-pastel-grey-100 hover:bg-transparent',
                    highlighted && 'border-deep-sky bg-transparent',
                  )}
                  type='submit'
                  name='ref'
                  value={ref}
                  disabled={isBusy}
                >
                  <span className='header'>{relative_ref}</span>
                  <span className='text text-franka-blue-200'>{provenanceLabel(provenance)}</span>
                  <span className='text'>
                    {staging?.ref === ref
                      ? `Staging: ${staging.state.toLowerCase()}`
                      : relative_ref === activeCheckpoint
                        ? 'Loaded'
                        : ref === handoffRef
                          ? 'From training: load this checkpoint'
                          : 'Load this checkpoint'}
                  </span>
                </button>
                {provenance && (
                  <NavLink className='text underline' to={`/training/jobs/${provenance.job_id}`}>
                    Open job {provenance.job_id}
                  </NavLink>
                )}
              </div>
            )
          })}
        </fetcher.Form>
      </Container>
    </dialog>
  )
}

import { useCallback, useEffect, useRef, useState } from 'react'
import { useFetcher } from 'react-router'

import Button from '@/components/Button'
import Container from '@/components/Container'
import Separator from '@/components/Container/Separator'
import TeleoperationButton from '@/components/TeleoperationActions/TeleoperationButton'
import { useToast } from '@/components/Toasts'

import { canPause, getButtonActions, KEYBOARD_CONFIG, PAUSE_OPTIONS, PAUSE_PAYLOAD } from './config'
import type { ButtonPlacement, ButtonSpec } from './types'

type InferenceActionsProps = {
  state: string
  ready: boolean
}

const buttonOrder: ButtonPlacement[] = ['left', 'middle', 'right'] as const

export default function InferenceActions({ state, ready }: InferenceActionsProps) {
  const fetcher = useFetcher<{ message?: string }>()
  const pauseFetcher = useFetcher<{ message?: string }>()
  const toast = useToast()
  const isBusy = fetcher.state !== 'idle'
  const isPauseBusy = pauseFetcher.state !== 'idle'
  const [pending, setPending] = useState<Extract<ButtonSpec, { disabled: false }> | null>(null)
  const confirmRef = useRef<HTMLDialogElement>(null)

  // Freeze the button set while a request is in flight so the operator never clicks a
  // button that changed under them between the poll and the click.
  const [stableState, setStableState] = useState(state)
  const [stableReady, setStableReady] = useState(ready)

  useEffect(() => {
    if (!isBusy) {
      setStableState(state)
      setStableReady(ready)
    }
  }, [isBusy, state, ready])

  // Not where Pause exists: Start/Reset requests block for the whole move, so the frozen PAUSED set would hide it
  const currentButtons = canPause(state) ? getButtonActions(state, ready) : getButtonActions(stableState, stableReady)
  const buttonConfigRef = useRef(currentButtons)

  useEffect(() => {
    buttonConfigRef.current = currentButtons
  }, [currentButtons])

  useEffect(() => {
    if (fetcher.state === 'idle' && fetcher.data?.message) {
      toast.show(fetcher.data.message, { variant: 'error' })
    }
    if (pauseFetcher.state === 'idle' && pauseFetcher.data?.message) {
      toast.show(pauseFetcher.data.message, { variant: 'error' })
    }
  }, [fetcher.state, fetcher.data, pauseFetcher.state, pauseFetcher.data, toast])

  const submit = useCallback(
    (action: Extract<ButtonSpec, { disabled: false }>) => {
      if (action.confirm) {
        setPending(action)
        confirmRef.current?.showModal()
        return
      }
      if (action.payload.operation === 'pause') {
        pauseFetcher.submit(action.payload, action.options)
      } else {
        fetcher.submit(action.payload, action.options)
      }
    },
    [fetcher, pauseFetcher],
  )

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.repeat || e.altKey || e.ctrlKey || e.metaKey) return
      const t = e.target as HTMLElement | null
      if (t?.tagName === 'INPUT' || t?.tagName === 'TEXTAREA') return
      const ce = t?.getAttribute('contenteditable')
      if (ce !== null && ce !== undefined && ce.toLowerCase() !== 'false') return

      // Pause is the stop; it bypasses the busy guard and the confirm dialog.
      if (e.key === 'Escape' && canPause(state) && !isPauseBusy) {
        e.preventDefault()
        confirmRef.current?.close()
        pauseFetcher.submit(PAUSE_PAYLOAD, PAUSE_OPTIONS)
        return
      }

      if (fetcher.state !== 'idle') return

      const buttonPlacement = KEYBOARD_CONFIG[e.key.toLowerCase()]
      if (!buttonPlacement) return
      const action = buttonConfigRef.current[buttonPlacement]
      if (action.disabled) return
      e.preventDefault()
      toast.show(
        <div className='flex flex-col gap-1'>
          <span className='leading-none'>{action.label}</span>
          <span className='text-franka-blue-200/90 leading-none font-normal'>Pressed {buttonPlacement} foot pedal</span>
        </div>,
        { duration: 1000 },
      )
      submit(action)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [fetcher, pauseFetcher, toast, submit, state, isPauseBusy])

  return (
    <>
      {buttonOrder.map((place) => {
        const action = currentButtons[place]
        const isPause = !action.disabled && action.payload.operation === 'pause'
        const disabled = action.disabled || (isPause ? isPauseBusy : isBusy)

        return (
          <TeleoperationButton
            key={place}
            Icon={action.Icon}
            placement={place}
            type={action.type}
            disabled={disabled}
            onClick={() => {
              if (disabled) return
              submit(action)
            }}
            label={action.label}
            ref={null}
          />
        )
      })}
      <dialog
        className='absolute backdrop:bg-black/80 open:inset-0 open:h-full open:w-full open:bg-transparent'
        ref={confirmRef}
      >
        <Container spacing='wide' className='absolute inset-0 m-auto h-fit max-w-128'>
          <span>{pending?.label}</span>
          <Separator />
          <span className='text'>{pending?.confirm}</span>
          <div className='screen:gap-3 flex w-full flex-row items-center justify-between gap-2'>
            <Button type='button' variant='outline' onClick={() => confirmRef.current?.close()}>
              Cancel
            </Button>
            <Button
              type='button'
              variant='primary'
              onClick={() => {
                confirmRef.current?.close()
                if (pending) fetcher.submit(pending.payload, pending.options)
              }}
            >
              {pending?.label}
            </Button>
          </div>
        </Container>
      </dialog>
    </>
  )
}

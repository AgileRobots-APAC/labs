import { X } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { useFetcher } from 'react-router'

import Container from '@/components/Container'
import { useToast } from '@/components/Toasts'

type InstructionProps = {
  instruction: string
  disabled: boolean
}

export default function Instruction({ instruction, disabled }: InstructionProps) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const fetcher = useFetcher<{ message?: string }>()
  const toast = useToast()
  const isBusy = fetcher.state !== 'idle'

  useEffect(() => {
    if (fetcher.state !== 'idle' || !fetcher.data) return
    if (fetcher.data.message) {
      toast.show(fetcher.data.message, { variant: 'error' })
    } else {
      dialogRef.current?.close()
    }
  }, [fetcher.state, fetcher.data, toast])

  return (
    <Container inline spacing='compact' title='Instruction'>
      <div className='w-full' />
      <span className='text shrink-0 leading-none'>{`"${instruction}"`}</span>
      <div className='w-full' />
      <button
        onClick={() => dialogRef.current?.showModal()}
        className='action keyboard-focus disabled:text-adriatic-200 h-full w-fit shrink-0 cursor-pointer rounded-sm px-2 py-1 disabled:cursor-not-allowed'
        disabled={disabled}
      >
        Change instruction
      </button>
      <dialog className='sidebar-menu' ref={dialogRef}>
        <Container spacing='compact' title='Change instruction'>
          <button
            aria-label='close'
            onClick={() => dialogRef.current?.close()}
            className='fullbleed-t fullbleed-r keyboard-focus absolute cursor-pointer rounded-sm'
          >
            <X className='stroke-franka-blue-600 h-6 w-6' />
          </button>
          <fetcher.Form
            className='screen:gap-3 flex w-full flex-col gap-2'
            method='post'
            action='/api/inference/instruction'
          >
            <textarea
              name='instruction'
              defaultValue={instruction}
              rows={3}
              className='keyboard-focus bg-pastel-grey-100 text w-full rounded-sm p-4'
            />
            <button
              type='submit'
              disabled={isBusy}
              className='keyboard-focus bg-deep-sky text w-fit cursor-pointer rounded-sm px-4 py-2 disabled:cursor-not-allowed'
            >
              Set instruction
            </button>
          </fetcher.Form>
        </Container>
      </dialog>
    </Container>
  )
}

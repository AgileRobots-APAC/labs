import { X } from 'lucide-react'

import Container from '@/components/Container'

type SidePanelProps = {
  title: string
  dialogRef: React.RefObject<HTMLDialogElement | null>
  children: React.ReactNode
}

// The side panel the Task and Model pickers use
export default function SidePanel({ title, dialogRef, children }: SidePanelProps) {
  return (
    <dialog className='sidebar-menu' ref={dialogRef}>
      <Container spacing='compact' title={title}>
        <button
          aria-label='close'
          onClick={() => dialogRef.current?.close()}
          className='fullbleed-t fullbleed-r keyboard-focus absolute cursor-pointer rounded-sm'
        >
          <X className='stroke-franka-blue-600 h-6 w-6' />
        </button>
        {children}
      </Container>
    </dialog>
  )
}

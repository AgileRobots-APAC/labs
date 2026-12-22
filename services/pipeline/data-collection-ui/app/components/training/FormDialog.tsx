import SidePanel from './SidePanel'

type FormDialogProps = {
  title: string
  dialogRef: React.RefObject<HTMLDialogElement | null>
  onSubmit: (form: FormData) => void
  children: React.ReactNode
}

export default function FormDialog({ title, dialogRef, onSubmit, children }: FormDialogProps) {
  return (
    <SidePanel title={title} dialogRef={dialogRef}>
      <form
        className='screen:gap-3 flex w-full flex-col gap-2 overflow-auto'
        onSubmit={(event) => {
          event.preventDefault()
          onSubmit(new FormData(event.currentTarget))
          dialogRef.current?.close()
        }}
      >
        {children}
        <button type='submit' className='keyboard-focus bg-deep-sky text w-fit cursor-pointer rounded-sm px-4 py-2'>
          Set
        </button>
      </form>
    </SidePanel>
  )
}

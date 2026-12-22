import clsx from 'clsx'

import type { Choice } from '@/training/newJob'

import SidePanel from './SidePanel'

type ChoiceDialogProps = {
  title: string
  choices: Choice[]
  selected: string
  onSelect: (value: string) => void
  dialogRef: React.RefObject<HTMLDialogElement | null>
}

export default function ChoiceDialog({ title, choices, selected, onSelect, dialogRef }: ChoiceDialogProps) {
  return (
    <SidePanel title={title} dialogRef={dialogRef}>
      <div className='screen:gap-3 flex flex-col content-start items-start gap-2 overflow-auto'>
        {choices.length === 0 && <span className='text'>Nothing to choose from.</span>}
        {choices.map(({ value, title: name, detail, disabledReason }) => (
          <button
            key={value}
            type='button'
            disabled={disabledReason !== undefined}
            onClick={() => {
              onSelect(value)
              dialogRef.current?.close()
            }}
            className={clsx(
              'keyboard-focus flex w-full cursor-pointer flex-col content-start items-start rounded-sm border-l-6 border-solid p-4 pl-[18px] text-left transition-colors disabled:cursor-not-allowed',
              value !== selected && 'border-pastel-grey-100 bg-pastel-grey-100 hover:bg-transparent',
              value === selected && 'border-deep-sky bg-transparent',
            )}
          >
            <span className={clsx('header', disabledReason && 'text-adriatic-300')}>{name}</span>
            <span className='text group-disabled:text-adriatic-200'>{disabledReason ?? detail}</span>
          </button>
        ))}
      </div>
    </SidePanel>
  )
}

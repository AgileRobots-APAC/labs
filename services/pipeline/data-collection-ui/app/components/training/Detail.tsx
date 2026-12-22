import clsx from 'clsx'

type DetailProps = { label: string; value: string; wide?: boolean; className?: string }

export default function Detail({ label, value, wide, className }: DetailProps) {
  return (
    <div className={clsx('screen:gap-2 flex min-w-0 flex-col items-start justify-start gap-1', wide && 'col-span-2')}>
      <span suppressHydrationWarning className={clsx('text max-w-full truncate', className)} title={value}>
        {value}
      </span>
      <span className='text text-franka-blue-200'>{label}</span>
    </div>
  )
}

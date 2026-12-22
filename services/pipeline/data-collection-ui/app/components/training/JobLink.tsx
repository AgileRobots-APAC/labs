import clsx from 'clsx'
import { NavLink } from 'react-router'

import type { JobState } from '@/api/training/schemas'
import useLocalizedDateTime from '@/utils/useLocalizedDateTime'

import { stateLabel, stateTone } from './format'

export type JobSummary = {
  id: string
  state: JobState
  recipe: string
  backend: string
  dataset: string
  step: string | null
  loss: number | null
  stale: boolean
  createdAt: string
}

export default function JobLink({ id, state, recipe, backend, dataset, step, loss, stale, createdAt }: JobSummary) {
  const { date, time } = useLocalizedDateTime(createdAt)
  return (
    <NavLink
      to={`/training/jobs/${id}`}
      className={({ isActive }) =>
        clsx(
          'screen:gap-5 screen:p-5 screen:pl-6 flex flex-col items-start justify-start gap-3 rounded-sm border-l-6 border-solid p-3 pl-[18px]',
          !isActive && 'border-pastel-grey-100 bg-pastel-grey-100',
          isActive && 'border-deep-sky bg-none',
        )
      }
    >
      <span className='header font-mono text-xs'>{id}</span>
      <div className='grid w-full grid-flow-row grid-cols-4 gap-y-1'>
        <span suppressHydrationWarning className='text'>
          {date}
        </span>
        <span suppressHydrationWarning className='text'>
          {time}
        </span>
        <span className='text'>{`${recipe} · ${backend === 'aws_batch' ? 'AWS' : backend}`}</span>
        <span className={clsx('text text-right', stateTone(state))}>
          {stale ? `${stateLabel(state)} (stale)` : stateLabel(state)}
        </span>
        <span className='text text-franka-blue-200 col-span-2 truncate' title={dataset}>
          {dataset}
        </span>
        <span className='text text-franka-blue-200 col-span-2 text-right'>
          {step ? `step ${step}${loss === null ? '' : ` · loss ${loss.toPrecision(3)}`}` : ''}
        </span>
      </div>
    </NavLink>
  )
}

import { ZoomIn, ZoomOut } from 'lucide-react'
import { useCallback, useMemo, useRef, useState } from 'react'

import type { ProgressEvent } from '@/api/training/schemas'

import { type Domain, lossPoints, nearestAtOrBefore, type Point, thin, ticks, zoomDomain } from './lossSeries'

// Validated pair; peach is under 3:1 on white, so the legend, end labels, markers and tooltip also carry identity
const TRAIN = '#2878d8'
const EVAL = '#df8a61'
const HEIGHT = 240
const PAD = { top: 12, right: 72, bottom: 28, left: 52 }
const MAX_TRAIN_POINTS = 1500

export default function LossChart({ events, totalSteps }: { events: ProgressEvent[]; totalSteps: number | null }) {
  const [width, setWidth] = useState(720)
  const [hoverStep, setHoverStep] = useState<number | null>(null)
  const [zoomed, setZoomed] = useState(false)
  const observer = useRef<ResizeObserver | null>(null)
  // A callback ref, because the chart mounts only once the first loss arrives
  const frame = useCallback((element: HTMLDivElement | null) => {
    observer.current?.disconnect()
    if (!element) return
    observer.current = new ResizeObserver(([entry]) => setWidth(Math.max(320, entry.contentRect.width)))
    observer.current.observe(element)
  }, [])

  const train = useMemo(() => thin(lossPoints(events, 'step'), MAX_TRAIN_POINTS), [events])
  const evaluation = useMemo(() => lossPoints(events, 'eval'), [events])
  const zoom = useMemo(() => zoomDomain(train, evaluation), [train, evaluation])

  if (train.length === 0 && evaluation.length === 0) {
    return <span className='text'>No loss reported yet.</span>
  }

  const all = [...train, ...evaluation]
  const full: Domain = {
    step: [0, Math.max(totalSteps ?? 0, ...all.map((point) => point.step), 1)],
    loss: [0, Math.max(...all.map((point) => point.loss)) * 1.05 || 1],
  }
  const {
    step: [minStep, maxStep],
    loss: [minLoss, maxLoss],
  } = zoomed && zoom ? zoom : full
  const visibleTrain = train.filter((point) => point.step >= minStep)
  const visibleEval = evaluation.filter((point) => point.step >= minStep)
  const plotWidth = width - PAD.left - PAD.right
  const plotHeight = HEIGHT - PAD.top - PAD.bottom
  const x = (step: number) => PAD.left + ((step - minStep) / (maxStep - minStep)) * plotWidth
  const y = (loss: number) => PAD.top + plotHeight - ((loss - minLoss) / (maxLoss - minLoss)) * plotHeight
  const path = (series: Point[]) =>
    series.map((point, index) => `${index ? 'L' : 'M'}${x(point.step)},${y(point.loss)}`).join('')

  const lastTrain = train.at(-1)
  const lastEval = evaluation.at(-1)
  const hoverTrain = hoverStep === null ? null : nearestAtOrBefore(train, hoverStep)
  const hoverEval = hoverStep === null ? null : nearestAtOrBefore(evaluation, hoverStep)

  const onMove = (event: React.PointerEvent<SVGRectElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    const step = minStep + ((event.clientX - box.left) / box.width) * (maxStep - minStep)
    const nearest = visibleTrain.reduce<Point | null>(
      (best, point) => (!best || Math.abs(point.step - step) < Math.abs(best.step - step) ? point : best),
      null,
    )
    setHoverStep(nearest?.step ?? Math.round(step))
  }

  return (
    <div ref={frame} className='relative w-full'>
      <div className='text mb-2 flex flex-row items-center gap-5'>
        <span className='flex items-center gap-2'>
          <svg width='16' height='8' aria-hidden>
            <line x1='0' y1='4' x2='16' y2='4' stroke={TRAIN} strokeWidth='2' />
          </svg>
          Train loss
        </span>
        <span className='flex items-center gap-2'>
          <svg width='16' height='8' aria-hidden>
            <line x1='0' y1='4' x2='16' y2='4' stroke={EVAL} strokeWidth='2' />
            <circle cx='8' cy='4' r='3' fill={EVAL} />
          </svg>
          Eval loss
        </span>
        {zoom && (
          <button
            type='button'
            aria-pressed={zoomed}
            onClick={() => setZoomed((value) => !value)}
            className='action keyboard-focus ms-auto flex cursor-pointer items-center gap-1 rounded-sm px-2 py-1'
          >
            {zoomed ? <ZoomOut className='h-4 w-4' /> : <ZoomIn className='h-4 w-4' />}
            {zoomed ? 'Full range' : 'Zoom'}
          </button>
        )}
      </div>
      <svg width={width} height={HEIGHT} role='img' aria-label='Train and eval loss by step'>
        {ticks(minLoss, maxLoss, 4).map((tick) => (
          <g key={`y${tick}`}>
            <line x1={PAD.left} x2={width - PAD.right} y1={y(tick)} y2={y(tick)} stroke='#e5e9ea' />
            <text x={PAD.left - 8} y={y(tick)} dy='0.32em' textAnchor='end' className='fill-franka-blue-200 text-xs'>
              {Number(tick.toPrecision(3))}
            </text>
          </g>
        ))}
        {ticks(minStep, maxStep, 6).map((tick) => (
          <text
            key={`x${tick}`}
            x={x(tick)}
            y={HEIGHT - 8}
            textAnchor='middle'
            className='fill-franka-blue-200 text-xs'
          >
            {tick.toLocaleString()}
          </text>
        ))}
        <path
          d={path(visibleTrain)}
          fill='none'
          stroke={TRAIN}
          strokeWidth='2'
          strokeLinejoin='round'
          strokeLinecap='round'
        />
        <path
          d={path(visibleEval)}
          fill='none'
          stroke={EVAL}
          strokeWidth='2'
          strokeLinejoin='round'
          strokeLinecap='round'
        />
        {visibleEval.map((point) => (
          <circle
            key={point.step}
            cx={x(point.step)}
            cy={y(point.loss)}
            r='4'
            fill={EVAL}
            stroke='white'
            strokeWidth='2'
          />
        ))}
        {lastTrain && (
          <text x={x(lastTrain.step) + 8} y={y(lastTrain.loss)} dy='0.32em' className='fill-franka-blue-600 text-xs'>
            {lastTrain.loss.toPrecision(3)}
          </text>
        )}
        {lastEval && (
          <text x={x(lastEval.step) + 8} y={y(lastEval.loss) - 12} dy='0.32em' className='fill-franka-blue-600 text-xs'>
            eval {lastEval.loss.toPrecision(3)}
          </text>
        )}
        {hoverStep !== null && (
          <line x1={x(hoverStep)} x2={x(hoverStep)} y1={PAD.top} y2={PAD.top + plotHeight} stroke='#9babb3' />
        )}
        <rect
          x={PAD.left}
          y={PAD.top}
          width={plotWidth}
          height={plotHeight}
          fill='transparent'
          onPointerMove={onMove}
          onPointerLeave={() => setHoverStep(null)}
        />
      </svg>
      {hoverStep !== null && (
        <div
          className='text pointer-events-none absolute top-8 rounded-sm bg-white px-3 py-2 shadow'
          style={{ left: Math.min(x(hoverStep) + 12, width - 180) }}
        >
          <div className='font-bold'>step {hoverStep.toLocaleString()}</div>
          <div>train {hoverTrain ? hoverTrain.loss.toPrecision(4) : '—'}</div>
          <div>eval {hoverEval ? `${hoverEval.loss.toPrecision(4)} @ ${hoverEval.step}` : '—'}</div>
        </div>
      )}
    </div>
  )
}

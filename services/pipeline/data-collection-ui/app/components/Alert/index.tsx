import clsx from 'clsx'
import { CircleAlert, Info, TriangleAlert } from 'lucide-react'

export type AlertSeverity = 'info' | 'warning' | 'error'

const STYLE = {
  info: { Icon: Info, icon: 'stroke-franka-blue-600', text: '' },
  warning: { Icon: TriangleAlert, icon: 'stroke-critical-peach-600', text: '' },
  error: { Icon: CircleAlert, icon: 'stroke-negative-600', text: 'text-negative-600 font-bold' },
} as const

export default function Alert({
  children,
  severity = 'info',
  multiline = false,
}: {
  children: React.ReactNode
  severity?: AlertSeverity
  multiline?: boolean
}) {
  const { Icon, icon, text } = STYLE[severity]
  return (
    <div
      className={clsx('flex flex-row justify-start gap-2', multiline ? 'items-start' : 'items-center')}
      role={severity === 'error' ? 'alert' : undefined}
    >
      <Icon className={`${icon} h-6 w-6 shrink-0`} />
      <span className={`text max-w-[80ch] ${text}`}>{children}</span>
    </div>
  )
}

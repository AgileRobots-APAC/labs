import type { SubmitOptions } from 'react-router'

export type ButtonPlacement = 'left' | 'middle' | 'right'

export type ButtonSeverity = 'primary' | 'positive' | 'warning' | 'negative' | 'default'

export type ButtonSpec = {
  label: string
  Icon: React.FunctionComponent<React.SVGProps<SVGSVGElement>>
  type: ButtonSeverity
} & (
  | { disabled: true }
  | {
      disabled: false
      options: SubmitOptions
      payload: Record<string, string>
      /** Set on anything that moves the robot; the operator must acknowledge before it is submitted. */
      confirm?: string
    }
)

export type ButtonSet = {
  [x in ButtonPlacement]: ButtonSpec
}

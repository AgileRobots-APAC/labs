import type { components } from './types'

type Schemas = components['schemas']

export type AvailableCheckpoint = Schemas['AvailableCheckpoint']
export type PolicyInfo = Schemas['PolicyInfo']
export type Provenance = Schemas['Provenance']
export type PolicyReadiness = Schemas['ReadinessResponse']['policies'][string]

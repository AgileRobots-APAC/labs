/**
 * Hand-written subset of the inference service's OpenAPI schema, in openapi-typescript shape.
 * Replace wholesale once the service is reachable:
 *   npx openapi-typescript http://localhost:3004/openapi.json -o app/api/inference/types.d.ts
 */

export interface paths {
  '/healthz': {
    parameters: { query?: never; header?: never; path?: never; cookie?: never }
    get: operations['healthz']
    put?: never
    post?: never
    delete?: never
    options?: never
    head?: never
    patch?: never
    trace?: never
  }
  '/readyz': {
    parameters: { query?: never; header?: never; path?: never; cookie?: never }
    get: operations['readyz']
    put?: never
    post?: never
    delete?: never
    options?: never
    head?: never
    patch?: never
    trace?: never
  }
  '/inference/status': {
    parameters: { query?: never; header?: never; path?: never; cookie?: never }
    get: operations['status']
    put?: never
    post?: never
    delete?: never
    options?: never
    head?: never
    patch?: never
    trace?: never
  }
  '/inference/policies': {
    parameters: { query?: never; header?: never; path?: never; cookie?: never }
    get: operations['policies']
    put?: never
    post?: never
    delete?: never
    options?: never
    head?: never
    patch?: never
    trace?: never
  }
  '/inference/checkpoints': {
    parameters: { query?: never; header?: never; path?: never; cookie?: never }
    get: operations['checkpointStatus']
    put?: never
    post: operations['stageCheckpoint']
    delete?: never
    options?: never
    head?: never
    patch?: never
    trace?: never
  }
  '/inference/checkpoints/available': {
    parameters: { query?: never; header?: never; path?: never; cookie?: never }
    get: operations['availableCheckpoints']
    put?: never
    post?: never
    delete?: never
    options?: never
    head?: never
    patch?: never
    trace?: never
  }
  '/inference/load': {
    parameters: { query?: never; header?: never; path?: never; cookie?: never }
    get?: never
    put?: never
    post: operations['load']
    delete?: never
    options?: never
    head?: never
    patch?: never
    trace?: never
  }
  '/inference/start': {
    parameters: { query?: never; header?: never; path?: never; cookie?: never }
    get?: never
    put?: never
    post: operations['start']
    delete?: never
    options?: never
    head?: never
    patch?: never
    trace?: never
  }
  '/inference/pause': {
    parameters: { query?: never; header?: never; path?: never; cookie?: never }
    get?: never
    put?: never
    post: operations['pause']
    delete?: never
    options?: never
    head?: never
    patch?: never
    trace?: never
  }
  '/inference/reset': {
    parameters: { query?: never; header?: never; path?: never; cookie?: never }
    get?: never
    put?: never
    post: operations['reset']
    delete?: never
    options?: never
    head?: never
    patch?: never
    trace?: never
  }
  '/inference/unload': {
    parameters: { query?: never; header?: never; path?: never; cookie?: never }
    get?: never
    put?: never
    post: operations['unload']
    delete?: never
    options?: never
    head?: never
    patch?: never
    trace?: never
  }
  '/inference/instruction': {
    parameters: { query?: never; header?: never; path?: never; cookie?: never }
    get?: never
    put?: never
    post: operations['setInstruction']
    delete?: never
    options?: never
    head?: never
    patch?: never
    trace?: never
  }
}

export interface components {
  schemas: {
    HealthResponse: { status: string }
    ReadinessResponse: {
      ready: boolean
      active_policy: string | null
      policies: {
        [policyType: string]: {
          ready: boolean
          missing_topics: string[]
          stale_topics: [string, number][]
        }
      }
    }
    EngineStatus: {
      state: string
      policy_type?: string | null
      checkpoint?: string | null
      instruction: string
      pause_reason?: string | null
    }
    PolicyInfo: { type: string; control_rate_hz: number }
    PolicyListResponse: { policies: components['schemas']['PolicyInfo'][] }
    Provenance: {
      job_id: string
      dataset_manifest_digest: string
      step: number
      manifest_digest: string
    }
    AvailableCheckpoint: {
      ref: string
      relative_ref: string
      source: string
      staged: boolean
      provenance?: components['schemas']['Provenance'] | null
    }
    AvailableCheckpointsResponse: {
      type: string
      checkpoints: components['schemas']['AvailableCheckpoint'][]
    }
    StageRequest: { type: string; ref: string }
    StageStatusResponse: {
      type: string
      ref: string
      state: string
      relative_ref?: string | null
      message?: string | null
    }
    LoadRequest: {
      type: string
      checkpoint: string
      kwargs?: { [key: string]: string }
      allow_contract_mismatch?: boolean
    }
    InstructionRequest: { instruction: string }
    HTTPError: { detail?: string }
    MismatchInfo: { field: string; checkpoint: string; requested: string; overridable: boolean }
    IncompatibleCheckpoint: {
      detail: string
      overridable: boolean
      mismatches: components['schemas']['MismatchInfo'][]
    }
  }
  responses: never
  parameters: never
  requestBodies: never
  headers: never
  pathItems: never
}

type ErrorResponse = {
  headers: { [name: string]: unknown }
  content: { 'application/json': components['schemas']['HTTPError'] }
}

type JsonResponse<T> = {
  200: { headers: { [name: string]: unknown }; content: { 'application/json': T } }
  400: ErrorResponse
  404: ErrorResponse
  409: ErrorResponse
  422: ErrorResponse
  500: ErrorResponse
}

// A 409 from load is either a busy engine or a checkpoint trained for another policy family or interface
type LoadResponse = Omit<JsonResponse<components['schemas']['EngineStatus']>, 409> & {
  409: {
    headers: { [name: string]: unknown }
    content: {
      'application/json': components['schemas']['HTTPError'] | components['schemas']['IncompatibleCheckpoint']
    }
  }
}

type NoParams = { query?: never; header?: never; path?: never; cookie?: never }

export interface operations {
  healthz: {
    parameters: NoParams
    requestBody?: never
    responses: JsonResponse<components['schemas']['HealthResponse']>
  }
  readyz: {
    parameters: NoParams
    requestBody?: never
    responses: JsonResponse<components['schemas']['ReadinessResponse']>
  }
  status: {
    parameters: NoParams
    requestBody?: never
    responses: JsonResponse<components['schemas']['EngineStatus']>
  }
  policies: {
    parameters: NoParams
    requestBody?: never
    responses: JsonResponse<components['schemas']['PolicyListResponse']>
  }
  availableCheckpoints: {
    parameters: { query: { type: string }; header?: never; path?: never; cookie?: never }
    requestBody?: never
    responses: JsonResponse<components['schemas']['AvailableCheckpointsResponse']>
  }
  checkpointStatus: {
    parameters: { query: { type: string; ref: string }; header?: never; path?: never; cookie?: never }
    requestBody?: never
    responses: JsonResponse<components['schemas']['StageStatusResponse']>
  }
  stageCheckpoint: {
    parameters: NoParams
    requestBody: { content: { 'application/json': components['schemas']['StageRequest'] } }
    responses: JsonResponse<components['schemas']['StageStatusResponse']>
  }
  load: {
    parameters: NoParams
    requestBody: { content: { 'application/json': components['schemas']['LoadRequest'] } }
    responses: LoadResponse
  }
  start: {
    parameters: NoParams
    requestBody?: never
    responses: JsonResponse<components['schemas']['EngineStatus']>
  }
  pause: {
    parameters: NoParams
    requestBody?: never
    responses: JsonResponse<components['schemas']['EngineStatus']>
  }
  reset: {
    parameters: NoParams
    requestBody?: never
    responses: JsonResponse<components['schemas']['EngineStatus']>
  }
  unload: {
    parameters: NoParams
    requestBody?: never
    responses: JsonResponse<components['schemas']['EngineStatus']>
  }
  setInstruction: {
    parameters: NoParams
    requestBody: { content: { 'application/json': components['schemas']['InstructionRequest'] } }
    responses: JsonResponse<components['schemas']['EngineStatus']>
  }
}

import 'react-router'

import { createRequestHandler } from '@react-router/express'
import express from 'express'
import createClient, { type Client } from 'openapi-fetch'

import { annotatorBaseUrl } from '../app/api/annotator/baseUrl'
import { DATA_COLLECTION_TARGET } from '../app/api/data-collection/baseUrl'
import type { paths } from '../app/api/data-collection/types'
import { INFERENCE_TARGET } from '../app/api/inference/baseUrl'
import type { paths as inferencePaths } from '../app/api/inference/types'
import { browserUrl } from '../app/api/serviceUrl'
import { trainingBaseUrl } from '../app/api/training/baseUrl'
import { TRAINING_CONFIG } from '../app/api/training/config.server'
import { trainingAuthHeaders } from '../app/api/training/token.server'
import type { paths as trainingPaths } from '../app/api/training/types'

declare module 'react-router' {
  interface AppLoadContext {
    DATA_COLLECTION_BROWSER_URL: URL
    DATA_COLLECTION_CLIENT: Client<paths, `${string}/${string}`>
    INFERENCE_CLIENT: Client<inferencePaths, `${string}/${string}`>
    NOMADIC_EPISODE_ANNOTATOR_URL: URL | null
    TRAINING_CLIENT: Client<trainingPaths, `${string}/${string}`>
  }
}

export const app = express()

const NOMADIC_EPISODE_ANNOTATOR_URL = annotatorBaseUrl(process.env.NOMADIC_EPISODE_ANNOTATOR_PORT)
const TRAINING_URL = trainingBaseUrl(TRAINING_CONFIG.port)

app.use(
  createRequestHandler({
    build: () => import('virtual:react-router/server-build'),
    getLoadContext(req) {
      return {
        DATA_COLLECTION_BROWSER_URL: browserUrl(req, DATA_COLLECTION_TARGET),
        DATA_COLLECTION_CLIENT: createClient<paths>({
          baseUrl: DATA_COLLECTION_TARGET.href,
          headers: {
            'Content-Type': 'application/json',
          },
        }),
        INFERENCE_CLIENT: createClient<inferencePaths>({
          baseUrl: INFERENCE_TARGET.href,
          headers: {
            'Content-Type': 'application/json',
          },
        }),
        // The bearer token stays in this server; loaders must never return the client or its headers
        TRAINING_CLIENT: createClient<trainingPaths>({
          baseUrl: TRAINING_URL.href,
          headers: {
            'Content-Type': 'application/json',
            ...trainingAuthHeaders(),
          },
        }),
        NOMADIC_EPISODE_ANNOTATOR_URL,
      }
    },
  }),
)

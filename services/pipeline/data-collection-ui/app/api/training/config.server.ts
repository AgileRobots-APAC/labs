import { readFileSync } from 'fs'
import yaml from 'js-yaml'

import { parseTrainingUiConfig, type TrainingUiConfig } from './config'

const CONFIG_FILE = process.env.TRAINING_CONFIG_FILE ?? '/workspace/config_training.yml'

function loadTrainingConfig(): TrainingUiConfig {
  try {
    return parseTrainingUiConfig(yaml.load(readFileSync(CONFIG_FILE, 'utf-8')))
  } catch (error) {
    // Degrades to the default port with cloud submission off, the safe side of every gate
    console.warn(`Training config ${CONFIG_FILE} unusable, using defaults:`, error)
    return { port: '3003', allowCloudSubmit: false }
  }
}

export const TRAINING_CONFIG = loadTrainingConfig()

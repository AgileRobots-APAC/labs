import { loadServiceTarget } from '../serviceUrl'

const CONFIG_FILE = process.env.INFERENCE_CONFIG_FILE ?? '/workspace/config_inference.yml'

export const INFERENCE_TARGET = loadServiceTarget(CONFIG_FILE, 'inference', '127.0.0.1:3004')

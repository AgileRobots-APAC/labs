import { readFileSync } from 'fs'

const TOKEN_FILE = process.env.TRAINING_OPERATOR_TOKEN_FILE ?? '/run/secrets/training-operator-token'

// Read per request, so a token created after the UI started is picked up without a restart
export function trainingAuthHeaders(): Record<string, string> {
  try {
    const token = readFileSync(TOKEN_FILE, 'utf-8').trim()
    return token ? { Authorization: `Bearer ${token}` } : {}
  } catch {
    return {}
  }
}

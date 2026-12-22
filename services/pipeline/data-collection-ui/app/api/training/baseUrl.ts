// The client carries the operator token, so the target must never follow a request's Host (the UI runs on host network)
export function trainingBaseUrl(port: string): URL {
  return new URL(`http://127.0.0.1:${port}`)
}

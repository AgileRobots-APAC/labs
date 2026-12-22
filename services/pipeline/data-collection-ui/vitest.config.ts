import path from 'path'
import { defineConfig } from 'vitest/config'

// Apart from vite.config.ts: the React Router plugin cannot run under Vitest
export default defineConfig({
  resolve: { alias: { '@': path.resolve(__dirname, 'app') } },
  test: { include: ['app/**/*.test.ts'], environment: 'node' },
})

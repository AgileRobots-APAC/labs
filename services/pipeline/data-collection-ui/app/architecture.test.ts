import { readdirSync, readFileSync } from 'node:fs'
import { join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const APP = fileURLToPath(new URL('.', import.meta.url))
const IMPORT = /^\s*(?:import|export)\s+(type\s+)?(?:[^'"]*?\sfrom\s+)?['"]([^'"]+)['"]/gm

type Import = { file: string; source: string; typeOnly: boolean }

function sources(directory: string): string[] {
  return readdirSync(directory, { recursive: true, encoding: 'utf-8' })
    .filter((name) => /\.tsx?$/.test(name) && !name.endsWith('.d.ts'))
    .map((name) => join(directory, name))
}

function imports(directory: string): Import[] {
  return sources(directory).flatMap((path) =>
    [...readFileSync(path, 'utf-8').matchAll(IMPORT)].map(([, type, source]) => ({
      file: relative(APP, path),
      source,
      typeOnly: type !== undefined,
    })),
  )
}

describe('architecture', () => {
  it('keeps training policy free of IO, frameworks and UI, reading API shapes as types only', () => {
    const allowed = ({ source, typeOnly }: Import) =>
      source.startsWith('./') ||
      source === 'vitest' ||
      source.startsWith('@/artifacts/') ||
      (typeOnly && source === '@/api/training/schemas')

    expect(imports(join(APP, 'training')).filter((item) => !allowed(item))).toEqual([])
  })

  it('keeps inference policy free of IO, frameworks, UI and training, reading API shapes as types only', () => {
    const allowed = ({ source, typeOnly }: Import) =>
      source.startsWith('./') ||
      source === 'vitest' ||
      source.startsWith('@/artifacts/') ||
      (typeOnly && source === '@/api/inference/schemas')

    expect(imports(join(APP, 'inference')).filter((item) => !allowed(item))).toEqual([])
  })

  it('keeps artifact refs, shared by training and inference, dependent on neither', () => {
    const allowed = ({ source }: Import) => source.startsWith('./') || source === 'vitest'

    expect(imports(join(APP, 'artifacts')).filter((item) => !allowed(item))).toEqual([])
  })

  it('keeps server-only modules, which hold the operator token and read files, out of components', () => {
    const serverOnly = ({ source }: Import) => source.endsWith('.server')

    expect(imports(join(APP, 'components')).filter(serverOnly)).toEqual([])
  })
})

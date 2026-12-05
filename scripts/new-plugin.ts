import { existsSync, mkdirSync, rmdirSync, unlinkSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { engines } from '../frontend/src/registry/engines.ts'

const [id, option, ...extra] = process.argv.slice(2)
const engine = option?.replace(/^--engine=/, '') ?? 'spatial-manifold'
if (!id || !/^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$/.test(id) || ['base', 'sample-mean'].includes(id)
    || extra.length || (option && !option.startsWith('--engine='))
    || !engines.some(value => value === engine)) {
  console.error('Usage: pnpm new-plugin <kebab-case-id> [--engine=' + engines.join('|') + ']')
  process.exit(1)
}

const root = fileURLToPath(new URL('../', import.meta.url))
const pluginsDir = join(root, 'frontend/src/plugins')
const dir = join(pluginsDir, id)
const runner = join(root, 'backend/app/runners', id + '.py')
const name = id.split('-').map(word => word[0].toUpperCase() + word.slice(1)).join(' ')
const files = new Map([
  [runner, `from .base import BaseRunner


class Runner(BaseRunner):
    def steps(self, dataset, params):
        raise NotImplementedError("Runner ${id} is under development.")
`],
  [join(dir, 'presets.ts'), `import type { Preset } from '../../registry'

export default [{ name: 'Default preset', dataset: [], camera: 'fit' }] satisfies Preset[]
`],
  [join(dir, 'adapter.ts'), `import type { SceneAdapter } from '../../registry'

const mount: SceneAdapter = () => ({
  apply(frame) { return [{ label: 'Tensor count', value: String(frame.tensors.length) }] },
  dispose() {},
})
export default mount
`],
  [join(dir, 'theory.mdx'), `import { LessonSection } from '../../core/lesson/LessonPanel'

<LessonSection tab="intuition">

{/* Describe what the learner will see in the scene. */}

</LessonSection>

<LessonSection tab="math">

{/* Introduce the formula and its variables. */}

</LessonSection>

<LessonSection tab="code">

{/* List the steps performed by the runner. */}

</LessonSection>
`],
  [join(dir, 'index.ts'), `import type { AlgorithmPlugin } from '../../registry'

export default {
  id: '${id}', name: '${name}',
  engine: '${engine}', category: 1, subcategory: 'Uncategorized',
  computeBackend: 'python-live', architectureFidelity: 'conceptual-inferred',
  fidelityNote: 'Plugin scaffold under development.', mvpTier: 'post-mvp',
  sliderInteractionMode: 'commit-on-release', supportsEpochStreaming: false, supportsPlayback: false,
  hyperparameters: [],
  theoryLoader: () => import('./theory.mdx'),
  sceneAdapter: () => import('./adapter'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin
`],
])

// Publish index.ts last so Vite discovers only a complete plugin.
const created: string[] = []
let ownsDir = false
try {
  if (existsSync(dir) || existsSync(runner)) throw new Error('Plugin already exists: ' + id)
  mkdirSync(pluginsDir, { recursive: true })
  mkdirSync(dir)
  ownsDir = true
  for (const [path, content] of files) {
    writeFileSync(path, content, { flag: 'wx' })
    created.push(path)
  }
  console.log('Created and registered ' + id + ' (' + engine + ').')
} catch (error) {
  for (const path of created.reverse()) unlinkSync(path)
  if (ownsDir) rmdirSync(dir)
  console.error(error instanceof Error ? error.message : error)
  process.exitCode = 1
}

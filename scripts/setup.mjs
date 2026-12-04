import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../', import.meta.url))
const { packageManager } = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'))
const version = command => spawnSync(command, { cwd: root, shell: true, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).stdout?.trim()
const localUv = fileURLToPath(new URL(process.platform === 'win32' ? '../.tools/Scripts/uv.exe' : '../.tools/bin/uv', import.meta.url))
const uv = existsSync(localUv) ? localUv : 'uv'

const target = process.argv[2] ?? 'all'
if (!['all', 'frontend', 'backend'].includes(target)) {
  console.error('Usage: node scripts/setup.mjs [frontend|backend|all]')
  process.exit(1)
}
if (target !== 'frontend' && spawnSync(uv, ['--version'], { stdio: 'ignore' }).status !== 0) {
  console.error('Install uv first: https://docs.astral.sh/uv/getting-started/installation/')
  process.exit(1)
}

if (target !== 'backend') {
  // Corepack reads packageManager. On Node installations without it, npm can run the same pinned pnpm.
  let pnpm = 'corepack pnpm'
  if ('pnpm@' + version('pnpm --version') === packageManager) pnpm = 'pnpm'
  else if (!version('corepack --version')) pnpm = 'npx --yes ' + packageManager
  const frontend = spawnSync(pnpm + ' install --frozen-lockfile', { cwd: root, shell: true, stdio: 'inherit' })
  if (frontend.status !== 0) process.exit(frontend.status ?? 1)
}
if (target !== 'frontend') {
  const backend = spawnSync(uv, ['sync', '--locked', '--project', 'backend'], { cwd: root, stdio: 'inherit' })
  process.exitCode = backend.status ?? 1
}

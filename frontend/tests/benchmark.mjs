import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { cpus, totalmem } from 'node:os'
import { chromium } from 'playwright'
import { preview } from 'vite'

const cases = [
  { id: 'linear-regression', preset: 'Linear Regression · 1,200 points', steps: 41, slider: ['Learning rate', 'learning_rate'] },
  { id: 'svm', preset: 'RBF SVM · two moons', steps: 1, slider: ['Gamma (γ)', 'gamma'] },
  { id: 'svm', preset: 'RBF SVM · two moons', steps: 1, slider: ['Gamma (γ)', 'gamma'], surface: true },
  { id: 'cart', preset: '12 points · 3 classes', steps: 1, slider: ['Maximum depth', 'max_depth'] },
  { id: 'k-means', preset: '2D K-Means dataset', steps: 3, slider: ['Number of clusters (K)', 'k'] },
  { id: 'pca', preset: '8 points in 3D · Spread in three directions', steps: 1 },
  { id: 'mlp', preset: 'XOR · Record every epoch', steps: 81 },
  { id: 'lenet-5', preset: 'Digit sequence · 7 → 0', steps: 2 },
  { id: 'vanilla-transformer', preset: 'Replay decoder prefixes · red fox runs', steps: 4 },
]

// All timestamps use the page clock. The observer never sends commands or changes playback.
function installMonitor() {
  let sample, previousTick = document.timeline.currentTime
  window.beginMeasurement = () => {
    sample = { frames: [], waits: [] }
    window.measurement = null
  }
  document.addEventListener('pointerup', event => {
    if (sample && event.target.matches('.controls input[type=range]')) sample.release = event.timeStamp
  }, true)

  const NativeSocket = WebSocket
  window.WebSocket = class extends NativeSocket {
    constructor(url, protocols) {
      super(url, protocols)
      if (protocols !== 'mlviz.v2') return
      this.addEventListener('message', ({ data }) => {
        if (!sample || sample.socket !== this) return
        const now = performance.now()
        if (data instanceof ArrayBuffer) {
          const header = new DataView(data)
          if (header.getUint32(8, true) !== sample.session) return
          sample.frames.push(header.getUint32(12, true))
          sample.waits.push([sample.pending, now])
          return
        }
        const status = JSON.parse(data)
        if (status.session_id !== sample.session) return
        if (status.state === 'computing') {
          sample.revision = status.revision
          sample.start = sample.pending = now
          sample.ticks = [previousTick]
        }
        if (status.revision !== sample.revision) return
        if (status.state === 'done') sample.end = now
        if (status.state === 'error') window.measurement = { error: status.message }
      })
    }

    send(data) {
      if (sample && typeof data === 'string') {
        const message = JSON.parse(data)
        if (message.type === 'START' || message.type === 'UPDATE_PARAMS') {
          sample.socket = this
          sample.session = message.session_id
          sample.params = message.params
          sample.sent = performance.now()
        }
        if (message.type === 'ACK' && sample.socket === this) sample.pending = performance.now()
      }
      super.send(data)
    }
  }

  function tick(frameTime) {
    // Use Chromium's frame clock for cadence. Callback execution can be delayed by a busy main thread.
    previousTick = frameTime
    requestAnimationFrame(tick)
    if (!sample?.start) return
    sample.ticks.push(frameTime)
    if (!sample.frames.length) return
    // Wait for the UI to commit the new step, then allow a paint before reading latency.
    const status = document.querySelector('.work-status').textContent
    if (sample.committed) sample.presented ??= performance.now()
    const visible = /^(?:Receiving steps|Complete) · Step (\d+)$/.exec(status)
    if (visible && sample.frames.includes(Number(visible[1]))) sample.committed = true
    if (sample.end && sample.presented && frameTime >= sample.end && status === 'Complete · Step ' + sample.frames.at(-1)) {
      delete sample.socket
      window.measurement = sample
      sample = null
    }
  }
  requestAnimationFrame(tick)
}

const round = value => Math.round(value * 10) / 10
const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length
const percentile = (values, fraction) => values.toSorted((a, b) => a - b)[Math.ceil(values.length * fraction) - 1]

function summarize(runs) {
  const gaps = [], waiting = []
  for (const { ticks, waits, start } of runs) {
    for (let i = 1; i < ticks.length; i++) {
      const a = ticks[i - 1], b = ticks[i]
      if (b <= start) continue
      gaps.push(b - a)
      // Count an interval only once even when several packets arrive in the same display frame.
      if (waits.some(([from, to]) => a < to && b > from)) waiting.push(b - a)
    }
  }
  assert.ok(waiting.length, 'No animation intervals overlapped a Python request')
  return {
    runs: runs.length,
    intervals: waiting.length,
    waitingFPS: round(1000 / mean(waiting)),
    sessionFPS: round(1000 / mean(gaps)),
    gapP95ms: round(percentile(gaps, 0.95)),
    over25msPct: round(100 * gaps.filter(gap => gap > 25).length / gaps.length),
    firstResultMs: round(percentile(runs.map(run => run.presented - run.sent), 0.5)),
  }
}

async function measure(page, action) {
  await page.evaluate(() => window.beginMeasurement())
  await action()
  const handle = await page.waitForFunction(() => window.measurement, null, { timeout: 90000 })
  const result = await handle.jsonValue()
  await handle.dispose()
  assert.ok(!result.error, result.error)
  assert.equal(await page.getByRole('alert').count(), 0)
  return result
}

async function measureSlider(page, [label, param]) {
  const slider = page.locator('.controls').getByRole('slider', { name: label, exact: true })
  const { width, height } = await slider.boundingBox()
  const min = Number(await slider.getAttribute('min'))
  const max = Number(await slider.getAttribute('max'))
  const latencies = []
  for (let i = 0; i < 22; i++) {
    const low = i % 2 === 0
    const change = await measure(page, () => slider.click({ position: { x: low ? 3 : width - 3, y: height / 2 } }))
    assert.equal(change.params[param], low ? min : max)
    assert.ok(change.release <= change.sent, 'The request must follow pointer release')
    if (i >= 2) latencies.push(change.presented - change.release)
  }
  return {
    slider: label + ' ' + min + ' ↔ ' + max,
    releaseP50ms: round(percentile(latencies, 0.5)),
    releaseP95ms: round(percentile(latencies, 0.95)),
  }
}

async function memory(session) {
  if (process.platform !== 'win32') return {}
  const { processInfo } = await session.send('SystemInfo.getProcessInfo')
  const ids = processInfo.map(item => item.id).filter(Number.isInteger)
  const script = `
    $server = (Get-NetTCPConnection -LocalPort 8000 -State Listen -LocalAddress 127.0.0.1 -ErrorAction SilentlyContinue).OwningProcess
    $browser = @(${ids.join(',')})
    $gpu = Get-CimInstance Win32_PerfRawData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction SilentlyContinue
    function Get-StudioMemory($ids) {
      if (!$ids) { return $null }
      $rss = (Get-Process -Id $ids -ErrorAction SilentlyContinue | Measure-Object WorkingSet64 -Sum).Sum
      $memory = @{ ramMiB = [math]::Round($rss / 1MB) }
      if ($gpu) {
        $usage = $gpu | Where-Object { [int]($_.Name.Split('_')[1]) -in $ids } | Measure-Object DedicatedUsage -Sum
        $memory.vramMiB = [math]::Round($usage.Sum / 1MB)
      }
      return $memory
    }
    @{ backend = Get-StudioMemory $server; chromium = Get-StudioMemory $browser } | ConvertTo-Json -Compress
  `
  return JSON.parse(execFileSync('powershell.exe', ['-NoProfile', '-Command', script], { encoding: 'utf8' }))
}

async function benchmark(browser) {
  const session = await browser.newBrowserCDPSession()
  const viewport = { width: 1440, height: 900 }
  const page = await browser.newPage({ viewport })
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  await page.goto('http://127.0.0.1:5173/')
  await page.getByText('Connected', { exact: true }).waitFor()
  const idleFPS = await page.evaluate(async () => {
    const start = await new Promise(requestAnimationFrame)
    let end
    for (let i = 0; i < 60; i++) end = await new Promise(requestAnimationFrame)
    return 60000 / (end - start)
  })
  await page.evaluate(installMonitor)
  const { gpu } = await session.send('SystemInfo.getInfo')
  console.log({ cpu: cpus()[0].model, ramGiB: round(totalmem() / 2 ** 30), chromium: browser.version(),
    renderer: gpu.auxAttributes.glRenderer, viewport, idleFPS: round(idleFPS) })

  for (const entry of cases) {
    console.log('Measuring', entry.preset, entry.surface ? '3D' : '')
    await page.getByLabel('Algorithm catalog').selectOption(entry.id)
    await page.getByLabel('Mode / dataset').selectOption({ label: entry.preset })
    await page.locator('.work-status').getByText('Ready', { exact: true }).waitFor()
    if (entry.surface) {
      await page.getByRole('button', { name: '3D', exact: true }).click()
      await page.getByRole('img', { name: /SVM decision surface/ }).waitFor()
    }
    if (entry.steps > 1) await page.getByLabel('Speed').selectOption('4')
    const button = page.getByRole('button', { name: 'Run model', exact: true })
    const count = entry.steps > 10 ? 5 : 20
    const runs = []
    for (let i = 0; i <= count; i++) {
      const run = await measure(page, () => button.click())
      assert.deepEqual(run.frames, Array.from({ length: entry.steps }, (_, step) => step))
      if (i > 0) runs.push(run)
    }
    const result = { preset: entry.preset + (entry.surface ? ' · 3D' : ''), steps: entry.steps,
      ...summarize(runs), ...await memory(session) }
    if (entry.slider) Object.assign(result, await measureSlider(page, entry.slider))
    await page.getByLabel('Algorithm catalog').selectOption('')
    assert.deepEqual(errors, [])
    console.log(JSON.stringify(result))
  }
}

const server = await preview({ preview: { host: '127.0.0.1', port: 5173, strictPort: true } })
let browser
try {
  browser = await chromium.launch({ args: ['--enable-gpu', '--force-high-performance-gpu'] })
  await benchmark(browser)
} finally {
  await browser?.close()
  await server.close()
}

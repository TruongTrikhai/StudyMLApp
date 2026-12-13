import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import { chromium } from 'playwright'
import { checkSessionResources, observeResources } from './session-resources.mjs'
import { decodeFrame } from '../src/core/protocol/protocol.ts'

let browser
before(async () => {
  browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
})
after(async () => { await browser?.close() })

async function studio(t) {
  const page = await browser.newPage()
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  t.after(async () => {
    await page.close()
    assert.deepEqual(errors, [])
  })
  await page.goto('http://127.0.0.1:5173/')
  return page
}

const button = (page, name) => page.getByRole('button', { name, exact: true })
const activeLine = page => page.locator('.code-lines [aria-current="step"]')
const finished = page => page.locator('.work-status').filter({ hasText: 'Complete' }).waitFor()
const metric = (page, label) => page.locator('.metrics > div').filter({ has: page.getByText(label, { exact: true }) }).locator('dd').innerText()

test('Release walkthrough rewinds a shorter XGBoost run, highlights its leaf and switches engines', async t => {
  const page = await studio(t)
  const { version } = JSON.parse(readFileSync(new URL('../../package.json', import.meta.url), 'utf8'))
  const health = await page.request.get('http://127.0.0.1:5173/api/health')
  assert.equal((await health.json()).version, version)
  await page.getByRole('banner').getByText('v' + version, { exact: true }).waitFor()

  const catalog = page.getByLabel('Algorithm catalog')
  const run = async () => {
    await button(page, 'Run model').click()
    await finished(page)
  }
  await catalog.selectOption('xgboost')
  await page.getByLabel('Speed').selectOption('4')
  await run()
  await page.getByText('Tree 6 of 6', { exact: true }).waitFor()
  const rounds = page.getByRole('slider', { name: 'Boosting rounds' })
  await rounds.fill('2')
  await rounds.press('Tab')
  await page.getByText('Tree 2 of 2', { exact: true }).waitFor()
  assert.match(await page.locator('.run-feedback').innerText(), /Final step only/)
  await run()
  await page.getByLabel('Inspect point').selectOption({ label: 'P5 (x = 4, y = 7)' })
  assert.equal(await metric(page, 'Prediction'), '6.92')
  await button(page, 'Step back').click()
  await page.getByText('Tree 1 of 2', { exact: true }).waitFor()
  assert.equal(await metric(page, 'Prediction'), '6.2')
  await page.getByRole('tab', { name: 'Math', exact: true }).click()
  const members = page.locator('.boost-point:has(.boost-member)')
  assert.equal(await members.count(), 0)
  await button(page, 'Leaf correction').click()
  assert.equal(await button(page, 'Inspect leaf x ≥ 4').getAttribute('aria-pressed'), 'true')
  assert.deepEqual(await members.evaluateAll(points => points.map(p => p.ariaLabel.split(' · ')[0])),
    ['Point 5', 'Point 6', 'Point 7', 'Point 8'])
  assert.equal(await metric(page, 'Tree change'), '+1.2')

  await catalog.selectOption('lenet-5')
  await run()
  await page.getByText(/All 13 shapes match, including the input/).waitFor()
  assert.equal(await page.locator('.boost-scene').count(), 0)
  await catalog.selectOption('vanilla-transformer')
  await run()
  await page.getByText(/Token IDs, masks and outputs match the CPU reference/).waitFor()
  assert.equal(await page.getByRole('figure', { name: 'Feature maps' }).count(), 0)
})

test('Guided demo follows the README through all three engines in one tab', async t => {
  const page = await studio(t)
  const catalog = page.getByLabel('Algorithm catalog')
  const mode = page.getByLabel('Mode / dataset')
  const speed = page.getByRole('combobox', { name: 'Speed', exact: true })
  const math = page.getByRole('tab', { name: 'Math', exact: true })
  const status = page.locator('.work-status')
  const run = async step => {
    await button(page, 'Run model').click()
    await finished(page)
    assert.equal(await status.innerText(), 'Complete · Step ' + step)
  }
  const services = page.getByRole('region', { name: 'Services' })
  await services.getByText('Running', { exact: true }).waitFor()
  await services.getByText('Connected', { exact: true }).waitFor()

  await catalog.selectOption('linear-regression')
  await mode.selectOption({ label: 'Linear Regression · 7 points on y = 2x + 1' })
  await speed.selectOption({ label: '4×' })
  await run(40)
  assert.equal(await metric(page, 'Slope w'), '2.00000')
  assert.equal(await metric(page, 'Intercept b'), '1.00000')
  await math.click()
  await button(page, 'Slope w').click()
  assert.equal(await button(page, 'Slope w').getAttribute('aria-pressed'), 'true')

  await mode.selectOption({ label: 'Linear Regression · 1,200 points' })
  await speed.selectOption({ label: '4×' })
  const rate = page.getByRole('slider', { name: 'Learning rate' })
  const steps = page.getByRole('slider', { name: 'Training steps' })
  await rate.press('Home')
  await steps.press('End')
  await finished(page)
  await run(120)
  assert.match(await page.locator('#timeline-lock').innerText(), /Steps 0–56 are locked/)
  await button(page, 'Step back').click()
  await page.getByText('Step 119 / 120', { exact: true }).waitFor()
  await button(page, 'Restart from step 0').click()
  await status.filter({ hasText: 'Paused · Step 0' }).waitFor()
  assert.equal(await page.locator('#timeline-lock').count(), 0)
  assert.equal(await metric(page, 'Slope w'), '0.00000')
  assert.equal(await rate.inputValue(), '0.01')
  assert.equal(await steps.inputValue(), '120')
  await button(page, 'Step forward').click()
  await status.filter({ hasText: 'Paused · Step 1' }).waitFor()

  await catalog.selectOption('lenet-5')
  await mode.selectOption({ label: 'Digit sequence · 7 → 0' })
  await run(1)
  const lesson = page.getByRole('region', { name: 'Selected layer lesson' })
  await button(lesson, 'pool2').click()
  await page.getByRole('combobox', { name: 'Channel', exact: true }).selectOption('1')
  const checkCell = async (digit, expected) => {
    await lesson.getByText('Digit ' + digit + ' · Channel 1, row 2, column 2').waitFor()
    const value = Number(await lesson.locator('output').innerText())
    assert.ok(Math.abs(value - expected) < 1e-4, 'Digit ' + digit + ' at pool2 returned ' + value)
  }
  await checkCell(0, 0.10582)
  await button(page, 'Step back').click()
  await checkCell(7, 0.82709)

  await catalog.selectOption('vanilla-transformer')
  await mode.selectOption({ label: 'Replay decoder prefixes · red fox runs' })
  await run(3)
  await page.getByRole('combobox', { name: 'Mask', exact: true }).selectOption({ label: 'Decoder self-attention' })
  await page.getByRole('combobox', { name: 'Head', exact: true }).selectOption('1')
  await page.getByRole('combobox', { name: 'Query token', exact: true }).selectOption({ label: '1 · runs' })
  await math.click()
  const formula = page.getByRole('region', { name: 'Attention formula' })
  await formula.getByRole('combobox').selectOption({ label: '4. Softmax' })
  await button(page, 'Step back').click()
  await page.getByText('Step 2 / 3', { exact: true }).waitFor()
  assert.equal(await formula.locator('output').innerText(), '[0.5772, 0.4228, 0.0000]')
})

test('Session resources after switching between active SVM, LeNet and Transformer runs', async t => {
  await checkSessionResources(t, await studio(t))
})

function checkReference(t, label, expected, actual, tolerance = 0) {
  const error = Math.abs(actual - expected)
  const measurement = `${label} | expected ${expected} | actual ${actual} | absolute error ${error} | tolerance ${tolerance}`
  t.diagnostic(measurement)
  assert.ok(Number.isFinite(error) && error <= tolerance, measurement)
}

function releaseCatalog() {
  const live = 'Model sliders update after a brief pause while dragging.'
  const release = 'Release a model slider to apply its value.'
  const fixed = 'Model parameters are set by this preset.'
  const digit = 'One 28 × 28 grayscale image, pixel values 0–255.'
  const tokens = 'Encoder and decoder inputs each accept 1–32 tokens.'
  const regression = ['Learning rate', 'Training steps']
  const core = [
    { id: 'linear-regression', hint: live, presets: [
      ['Linear Regression · 7 points on y = 2x + 1', '7 / 5,000 points', /residual/i, regression],
      ['Logistic Regression · binary classification', '10 / 5,000 points', /threshold/i, [...regression, 'Classification threshold']],
      ['Linear Regression · 1,200 points', '1,200 / 5,000 points', /residual/i, regression],
    ] },
    { id: 'svm', hint: release, presets: [
      ['Linear SVM · two moons', '36 / 5,000 points', /linear kernel/i, ['Penalty C']],
      ['RBF SVM · two moons', '36 / 3,000 points', /RBF kernel/i, ['Penalty C', 'Gamma (γ)']],
    ] },
    { id: 'cart', hint: live, presets: [
      ['12 points · 3 classes', '12 / 5,000 points', /root to leaf/i, ['Maximum depth']],
      ['16 points · Multiple splits', '16 / 5,000 points', /root to leaf/i, ['Maximum depth']],
      ['6 points · One class', '6 / 5,000 points', /root to leaf/i, ['Maximum depth']],
    ] },
    { id: 'k-means', hint: live, presets: [
      ['2D K-Means dataset', '6 / 5,000 points', /initial centers/i, ['Number of clusters (K)']],
      ['6 points · Empty cluster C2', '6 / 5,000 points', /initial centers/i, ['Number of clusters (K)']],
    ] },
    { id: 'pca', hint: fixed, presets: [
      ['8 points in 3D · One dominant direction', '8 / 5,000 points', /greatest spread/i],
      ['8 points in 3D · Spread in three directions', '8 / 5,000 points', /greatest spread/i],
    ] },
    { id: 'mlp', hint: fixed, presets: [
      ['XOR · Record every 10 epochs', '16 / 1,024 points', /opposite signs/i],
      ['XOR · Record every epoch', '16 / 1,024 points', /opposite signs/i],
    ] },
    { id: 'lenet-5', hint: fixed, presets: [
      ['Digit 7 · local grayscale image', digit, /compare inputs/i],
      ['Digit 0 · local grayscale image', digit, /compare inputs/i],
      ['Digit sequence · 7 → 0', 'Two 28 × 28 grayscale images, pixel values 0–255.', /image history/i],
    ] },
    { id: 'vanilla-transformer', backend: 'python-tiny', hint: fixed, presets: [
      ['Reverse three words · red fox runs', tokens, /next token/i],
      ['Replay decoder prefixes · red fox runs', tokens, /next token/i],
    ] },
  ]
  const density = ['Epsilon (ε)', 'Min samples']
  const boosting = ['Boosting rounds', 'Learning rate (η)']
  const extensions = [
    { id: 'ridge-lasso', hint: live, presets: [
      ['Ridge · L2 penalty', '4 / 5,000 points', /least-squares fit/i, ['Penalty α']],
      ['Lasso · L1 penalty', '4 / 5,000 points', /diamond/i, ['Penalty α']],
      ['Ridge · Correlated features', '4 / 5,000 points', /second weight/i, ['Penalty α']],
      ['Lasso · Correlated features', '4 / 5,000 points', /correlated features/i, ['Penalty α']],
    ] },
    { id: 'dbscan', hint: live, presets: [
      ['Two groups and an outlier', '12 / 5,000 points', /inspect P12/i, density],
      ['A chain of neighbors', '8 / 5,000 points', /noise to border/i, density],
    ] },
    { id: 'xgboost', hint: release, presets: [
      ['Eight points on a staircase', '8 / 5,000 points', /first tree/i, boosting],
      ['A peak between two valleys', '10 / 5,000 points', /overall error/i, boosting],
    ] },
  ]
  return { core, extensions }
}

async function checkCatalog(page, entries) {
  const catalog = page.getByLabel('Algorithm catalog')
  const mode = page.getByLabel('Mode / dataset')
  const form = page.locator('.controls')
  for (const { id, backend = 'python-live', hint, presets } of entries) {
    await catalog.selectOption(id)
    await mode.waitFor()
    const header = page.locator('.plugin-title')
    assert.equal(await header.getByText('Compute backend', { exact: true }).locator('+ dd').innerText(), backend, id)
    assert.equal(await header.getByText('Architecture fidelity', { exact: true }).locator('+ dd').innerText(), 'verified-open', id)
    assert.deepEqual((await mode.locator('option').allTextContents()).sort(), presets.map(([name]) => name).sort(), id)
    for (const [name, input, intuition, sliders = []] of presets) {
      await mode.selectOption({ label: name })
      await form.getByText(name, { exact: true }).waitFor()
      assert.equal(await form.locator('.dataset-size').innerText(), input, name)
      await form.getByText(hint, { exact: true }).waitFor()
      assert.equal(await form.getByRole('slider').count(), sliders.length, name)
      for (const label of sliders) assert.ok(await form.getByRole('slider', { name: label, exact: true }).isEnabled(), name)
      assert.ok(await button(form, 'Run model').isEnabled(), name)

      for (const section of ['Intuition', 'Math', 'Pseudocode']) {
        await page.getByRole('tab', { name: section, exact: true }).click()
        const panel = page.getByRole('tabpanel', { name: section, exact: true })
        if (section === 'Intuition') assert.match(await panel.innerText(), intuition, name)
        if (section === 'Math') {
          assert.ok(await panel.locator('.katex').count() > 0, name)
          assert.equal(await panel.locator('.katex-error').count(), 0, name)
        }
        if (section === 'Pseudocode') {
          const lines = await panel.getByRole('listitem').allInnerTexts()
          assert.ok(lines.length >= 3 && lines.every(line => line.trim()), name)
        }
      }
    }
  }
}

test('Core catalog opens every preset with its input limits, controls and three lessons', async t => {
  await checkCatalog(await studio(t), releaseCatalog().core)
})

test('Release catalog checks all three lessons and controls on the eight additional presets', async t => {
  await checkCatalog(await studio(t), releaseCatalog().extensions)
})

test('Release accuracy compares fitted weights, cluster membership and boosting predictions', async t => {
  const page = await studio(t)
  const catalog = page.getByLabel('Algorithm catalog')
  const mode = page.getByLabel('Mode / dataset')
  let last
  page.on('websocket', ws => ws.on('framereceived', ({ payload }) => {
    if (Buffer.isBuffer(payload)) last = decodeFrame(Uint8Array.from(payload).buffer)
  }))
  // Ridge and Lasso at alpha = 1, DBSCAN at epsilon = 1 and min_samples = 4,
  // and XGBoost after six trees at eta = 0.5. Rows stay in fixture order.
  const references = {
    'ridge-lasso': [[1.6, 0.2], [1, 0], [6 / 13, -18 / 13], [0, -0.5]],
    dbscan: [[0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, -1], [0, 0, 0, 0, 0, -1, -1, -1]],
    xgboost: [
      [1.6279753, 1.6279753, 3.0877967, 3.0877967, 6.927797, 6.927797, 8.362976, 8.362976],
      [2.5860138, 2.5860138, 2.5860138, 6.0072784, 6.0072784, 6.0072784, 6.0072784, 4.012609, 2.4848313, 2.4848313],
    ],
  }
  for (const { id, presets } of releaseCatalog().extensions) {
    await catalog.selectOption(id)
    for (const [index, [name]] of presets.entries()) {
      await mode.selectOption({ label: name })
      await page.locator('.work-status').getByText('Ready', { exact: true }).waitFor()
      if (id !== 'ridge-lasso') await page.locator('.playback select').selectOption('4')
      last = undefined
      await button(page, 'Run model').click()
      await finished(page)
      const expected = references[id][index]
      const actual = last.tensors.find(tensor => tensor.tensorId === 1).values
      assert.equal(actual.length, expected.length, name)
      const maxError = Math.max(...expected.map((value, i) => Math.abs(actual[i] - value)))
      checkReference(t, name + ' · maximum absolute error', 0, maxError, id === 'dbscan' ? 0 : 2e-6)
      await page.getByRole('tab', { name: 'Pseudocode' }).click()
      assert.equal(await activeLine(page).count(), 1, name)
      if (id === 'ridge-lasso') {
        const weights = await page.locator('.weight-bar:last-child span').allTextContents()
        assert.deepEqual(weights.map(Number), expected.map(v => Number(v.toFixed(5))))
      } else if (id === 'dbscan') {
        assert.equal(await metric(page, 'Noise'), String(expected.filter(v => v === -1).length))
        assert.match(await activeLine(page).innerText(), /Return labels/)
      } else {
        assert.equal(last.stepId, 6)
        assert.equal(Number(await metric(page, 'Prediction')), Number(expected[0].toFixed(3)))
      }
    }
  }
})

test('Release resources closes every preset and discards late frames across the entire catalog', async t => {
  const page = await studio(t)
  await page.evaluate(observeResources)
  const cdp = await page.context().newCDPSession(page)
  const catalog = page.getByLabel('Algorithm catalog')
  const { core, extensions } = releaseCatalog()
  const entries = [...core, ...extensions]
  const ids = await catalog.locator('option').evaluateAll(options => options.map(o => o.value).filter(Boolean))
  assert.deepEqual(ids.sort(), entries.map(entry => entry.id).sort())
  let sessions = 0
  for (const { id, presets } of entries) {
    await catalog.selectOption(id)
    for (const [name] of presets) {
      await page.getByLabel('Mode / dataset').selectOption({ label: name })
      await page.locator('.controls').getByText(name, { exact: true }).waitFor()
      const status = page.locator('.work-status')
      await status.getByText('Ready', { exact: true }).waitFor()
      // Leave streaming models as soon as their first frame is on screen.
      await button(page, 'Run model').click()
      await status.filter({ hasText: /· Step [0-9]+|Error/ }).waitFor()
      assert.match(await status.innerText(), /· Step [0-9]+/, name)
      assert.equal(await page.locator('.plugin-page [role=alert]').count(), 0, name)
      sessions++
    }
  }
  await catalog.selectOption('')
  await page.waitForFunction(() => {
    const { sockets, textures, contexts } = window.sessionAudit.counts()
    return !sockets && !textures && !contexts
  })
  const after = await page.evaluate(() => window.sessionAudit.counts())
  assert.equal(after.cancelled, sessions)
  assert.equal(after.lateFrames, sessions - 1)
  assert.equal(after.keyListeners, 0)
  await cdp.send('HeapProfiler.collectGarbage')
  assert.deepEqual(await page.evaluate(() => window.sessionAudit.retained()), { frames: 0, contexts: 0 })
  t.diagnostic(`${entries.length} plugins, ${sessions} sessions closed, ${after.lateFrames} delayed frames, ${after.textures} live textures`)
})

test('Core catalog applies live model sliders while held and SVM sliders on release', async t => {
  const page = await studio(t)
  await page.clock.install()
  const commands = []
  page.on('websocket', ws => ws.on('framesent', ({ payload }) => {
    const cmd = JSON.parse(payload)
    if (cmd.algo_id === 'svm' || cmd.type === 'UPDATE_PARAMS') commands.push(cmd)
  }))
  for (const [id, label, value] of [
    ['linear-regression', 'Training steps', 2], ['cart', 'Maximum depth', 1],
    ['k-means', 'Number of clusters (K)', 3], ['svm', 'Penalty C', 4],
  ]) {
    await page.getByLabel('Algorithm catalog').selectOption(id)
    const slider = page.locator('.controls').getByRole('slider', { name: label, exact: true })
    await setRange(slider, value)
    await page.clock.runFor(200)
    if (id === 'svm') {
      assert.equal(await page.locator('.work-status').innerText(), 'Awaiting release')
      assert.ok(await button(page, 'Run model').isDisabled())
      assert.equal(commands.length, 0)
      await slider.dispatchEvent('pointerup')
    }
    await finished(page)
  }
  assert.equal(commands.length, 1)
  assert.equal(commands[0].params.C, 4)
})

test('Run feedback blocks an oversized dataset before mounting the scene and recovers on a valid preset', async t => {
  const page = await studio(t)
  const sample = JSON.parse(readFileSync(new URL('../../tests/fixtures/k-means-2d.json', import.meta.url), 'utf8'))
  const dataset = Array(5001).fill([0, 1])
  await page.route('**/tests/fixtures/k-means-2d.json*', route => route.fulfill({
    contentType: 'application/javascript', body: 'export default ' + JSON.stringify({ ...sample, dataset }),
  }))
  const sockets = []
  page.on('websocket', socket => sockets.push(socket.url()))
  await page.getByLabel('Algorithm catalog').selectOption('k-means')
  assert.match(await page.getByRole('alert').innerText(), /5,001 points.*limit is 5,000.*Choose another dataset/)
  assert.ok(await button(page, 'Run model').isDisabled())
  assert.equal(await page.locator('.scene-stage').count(), 0)
  assert.equal(sockets.length, 0)
  await page.getByLabel('Mode / dataset').selectOption('1')
  await page.locator('.work-status').getByText('Ready', { exact: true }).waitFor()
  assert.equal(await page.getByRole('alert').count(), 0)
  await page.getByLabel('Speed').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(sockets.length, 1)
})

test('Run feedback coalesces rapid changes and distinguishes a preview from a full run', async t => {
  const page = await studio(t)
  const updates = []
  page.on('websocket', ws => ws.on('framesent', ({ payload }) => {
    const cmd = JSON.parse(payload)
    if (cmd.type === 'UPDATE_PARAMS') updates.push(cmd.params)
  }))
  await setRange(page.getByRole('slider', { name: 'Training steps' }), 3)
  await finished(page)
  const pending = await page.locator('[name=learning_rate]').evaluate(input => {
    const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set
    for (const value of [0.1, 0.2, 0.4, 0.3, 0.05]) {
      set.call(input, String(value))
      input.dispatchEvent(new Event('input', { bubbles: true }))
    }
    return {
      status: document.querySelector('.work-status').textContent,
      previous: document.querySelector('.scene-stage').dataset.previous,
      busy: document.querySelector('.scene-stage').getAttribute('aria-busy'),
      runDisabled: document.querySelector('.controls [type=submit]').disabled,
      timelineDisabled: document.querySelector('#timeline').disabled,
    }
  })
  assert.deepEqual(pending, { status: 'Updating', previous: 'true', busy: 'true', runDisabled: true, timelineDisabled: true })
  await finished(page)
  assert.deepEqual(updates, [{ learning_rate: 0.05, epochs: 3 }])
  assert.match(await page.locator('.run-feedback').innerText(), /Final step only.*Run model/)
  assert.equal(await page.locator('.computing-badge').count(), 0)
  assert.equal(await page.locator('#timeline').getAttribute('min'), '3')
  const preview = await page.locator('.metrics').innerText()
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(await page.locator('.metrics').innerText(), preview)
  assert.equal(await page.locator('#timeline').getAttribute('min'), '0')
  assert.ok(await button(page, 'Play').isEnabled())
  assert.doesNotMatch(await page.locator('.run-feedback').innerText(), /Final step only/)
})

async function installFrameDelay(page) {
  // Hold real binary replies after the Python status messages, without relying on CPU speed.
  await page.evaluate(() => {
    const Native = window.WebSocket
    window.held = []
    window.WebSocket = class extends Native {
      constructor(...args) {
        super(...args)
        this.addEventListener('message', event => {
          if (!window.holdFrames || !(event.data instanceof ArrayBuffer)) return
          event.stopImmediatePropagation()
          window.held.push(() => this.dispatchEvent(new MessageEvent('message', { data: event.data })))
        })
      }
    }
  })
}

test('Run feedback keeps restart available during computation and rejects the old reply', async t => {
  const page = await studio(t)
  await installFrameDelay(page)
  await setRange(page.locator('[name=epochs]'), 4)
  await finished(page)
  await page.evaluate(() => { window.holdFrames = true })
  await page.locator('[name=learning_rate]').press('ArrowRight')
  await page.waitForFunction(() => window.held.length === 1)
  const feedback = page.locator('.run-feedback')
  const restart = button(page, 'Restart from step 0')
  const cancel = button(page.locator('.controls'), 'Cancel run')
  assert.match(await feedback.innerText(), /Computing[\s\S]*previous result from step 4/)
  assert.ok(await cancel.isEnabled())
  assert.ok(await restart.isEnabled())
  assert.ok(await button(page, 'Play').isDisabled())
  await restart.click()
  await page.waitForFunction(() => window.held.length === 2)
  assert.match(await feedback.innerText(), /Restarting[\s\S]*pause at step 0/)
  assert.equal(await page.locator('.playback-caption output').innerText(), 'No steps yet')
  assert.equal(await page.locator('.metrics dd').count(), 0)
  assert.ok(await restart.isDisabled())
  assert.ok(await cancel.isEnabled())
  assert.ok(await page.locator('[name=epochs]').isDisabled())
  await page.evaluate(() => { window.holdFrames = false; window.held[1]() })
  await page.locator('.work-status').getByText('Paused · Step 0', { exact: true }).waitFor()
  await page.evaluate(() => window.held[0]())
  assert.equal(await metric(page, 'Slope w'), '0.00000')
  assert.equal(await page.locator('.playback-caption output').innerText(), 'Step 0 / 0')
  assert.equal(await page.locator('.scene-stage').getAttribute('aria-busy'), 'false')
  assert.ok(await button(page, 'Play').isEnabled())
  assert.ok(await button(page, 'Step forward').isEnabled())
  await cancel.click()
  await page.locator('.work-status').getByText('Canceled', { exact: true }).waitFor()
  assert.ok(await button(page, 'Run model').isEnabled())
})

test('LeNet-5 runs the local digit and reports each measured layer shape', async t => {
  const page = await studio(t)
  await page.getByRole('combobox', { name: 'Algorithm catalog' }).selectOption('lenet-5')
  const plugin = page.getByRole('region', { name: 'LeNet-5', exact: true })
  const preview = plugin.getByRole('img', { name: 'Padded grayscale input' })
  const table = plugin.getByRole('table', { name: 'LeNet layer shapes' })
  const rows = table.locator('tbody tr')
  await preview.waitFor()
  assert.deepEqual(await preview.evaluate(canvas => {
    const ctx = canvas.getContext('2d')
    return [canvas.width, canvas.height, ctx.getImageData(0, 0, 1, 1).data[0], ctx.getImageData(15, 8, 1, 1).data[0]]
  }), [32, 32, 0, 255])
  assert.equal(await rows.first().locator('td').last().innerText(), '—')
  await button(plugin, 'Run model').click()
  await finished(page)
  await plugin.getByText(/All 13 shapes match, including the input/).waitFor()
  const shapes = ['1 × 1 × 32 × 32', '1 × 6 × 28 × 28', '1 × 6 × 28 × 28', '1 × 6 × 14 × 14',
    '1 × 16 × 10 × 10', '1 × 16 × 10 × 10', '1 × 16 × 5 × 5', '1 × 400', '1 × 120', '1 × 120',
    '1 × 84', '1 × 84', '1 × 10']
  assert.deepEqual(await rows.locator('td:last-child').allTextContents(), shapes)
  await plugin.getByText('Output logits · 10 digits').click()
  const scores = await plugin.locator('.lenet-logits dd').allTextContents()
  assert.equal(scores.length, 10)
  assert.ok(scores.every(s => /^-?\d+\.\d{5}$/.test(s)))
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await plugin.locator('.lenet-forward').evaluate(el => el.scrollWidth <= el.clientWidth))
})

test('LeNet-5 decodes six hook tensors from one frame and displays the selected channel', async t => {
  const page = await studio(t)
  const frames = []
  page.on('websocket', ws => ws.on('framereceived', ({ payload }) => {
    if (Buffer.isBuffer(payload)) frames.push(decodeFrame(Uint8Array.from(payload).buffer))
  }))
  await page.getByLabel('Algorithm catalog').selectOption('lenet-5')
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(frames.length, 1)
  const [{ tensors, stepId }] = frames
  assert.equal(stepId, 0)
  assert.equal(tensors.filter(t => t.dtype === 'u8' && t.minmax).length, 6)
  const info = JSON.parse(new TextDecoder().decode(tensors[0].values))
  const figure = page.getByRole('figure', { name: 'Feature maps' })
  const layer = figure.getByRole('combobox', { name: 'Feature layer', exact: true })
  const channel = figure.getByRole('combobox', { name: 'Channel', exact: true })
  assert.deepEqual(await layer.locator('option').allTextContents(), ['conv1', 'relu1', 'pool1', 'conv2', 'relu2', 'pool2'])
  const rows = figure.getByRole('table', { name: 'Feature map values' }).locator('tbody tr')
  for (const [name, c] of [['pool2', 15], ['conv1', 5], ['conv2', 3]]) {
    await layer.selectOption({ label: name })
    assert.equal(await channel.inputValue(), '0')
    await channel.selectOption(String(c))
    const source = info.layers.find(l => l.name === name)
    const tensor = tensors.find(t => t.tensorId === source.tensor_id)
    assert.equal(tensor.dtype, 'u8')
    const [, , h, w] = tensor.shape, y = Math.floor(h / 2), x = Math.floor(w / 2)
    const [lo, hi] = tensor.minmax, code = tensor.values[(c * h + y) * w + x]
    const decoded = lo + (hi - lo) * code / 255, exact = source.center_values[c]
    const actual = (await rows.locator('td').allTextContents()).map(Number)
    const expected = [lo, lo, hi, hi, exact, decoded]
    assert.ok(expected.every((v, i) => Math.abs(v - actual[i]) < 1e-7))
    assert.ok(Math.abs(actual[4] - actual[5]) <= (hi - lo) / 510 + 1e-7)
    assert.ok(Math.abs(Number(await figure.getByLabel('Cell error').innerText()) - Math.abs(exact - decoded)) < 1e-8)
    const canvas = figure.getByRole('img', { name: name + ' activation heatmap, channel ' + c + ', ' + h + ' rows by ' + w + ' columns' })
    const bounds = await canvas.boundingBox(), marker = await figure.locator('.heatmap-cell-marker').boundingBox()
    assert.ok(Math.abs(marker.x - bounds.x - x * bounds.width / w) < 1)
    assert.ok(Math.abs(marker.y - bounds.y - y * bounds.height / h) < 1)
    const pixels = await canvasPixels(canvas)
    const rgb = await pixels.evaluate(({ data, width, height }, [x, y, w, h]) => {
      const offset = 4 * (width * Math.floor((y + 0.5) * height / h) + Math.floor((x + 0.5) * width / w))
      return Array.from(data.slice(offset, offset + 3))
    }, [x, y, w, h])
    await pixels.dispose()
    const stops = [[31, 50, 103], [36, 147, 137], [249, 218, 112]]
    const t = (hi === lo ? 0.5 : code / 255) * 2, start = Math.min(1, Math.floor(t))
    assert.ok(rgb.every((v, i) => Math.abs(v - (stops[start][i] + (t - start) * (stops[start + 1][i] - stops[start][i]))) < 2))
  }
  assert.equal(frames.length, 1, 'switching maps uses the same forward pass')
})

test('Core accuracy · LeNet sliding kernel follows the selected cell and reproduces both convolutions', async t => {
  const page = await studio(t)
  const frames = []
  page.on('websocket', ws => ws.on('framereceived', ({ payload }) => {
    if (Buffer.isBuffer(payload)) frames.push(decodeFrame(Uint8Array.from(payload).buffer))
  }))
  await page.getByLabel('Algorithm catalog').selectOption('lenet-5')
  await button(page, 'Run model').click()
  await finished(page)
  const { tensors } = frames[0]
  const info = JSON.parse(new TextDecoder().decode(tensors[0].values))
  const figure = page.getByRole('figure', { name: 'Feature maps' })
  const kernel = page.getByRole('region', { name: 'Sliding kernel' })
  const layer = figure.getByRole('combobox', { name: 'Feature layer' })
  const channel = figure.getByRole('combobox', { name: 'Channel', exact: true })
  const row = figure.getByRole('slider', { name: 'Output row' })
  const col = figure.getByRole('slider', { name: 'Output column' })
  const result = async label => Number(await kernel.getByText(label, { exact: true }).locator('+ dd').innerText())
  const matrix = title => kernel.getByRole('table', { name: title }).locator('td').evaluateAll(cells => cells.map(c => Number(c.title)))
  async function check(name, out, y, x, inputChannel) {
    const get = role => tensors.find(t => t.tensorId === info.convolutions[name][role])
    const input = get('input'), weights = get('weights'), bias = get('bias').values[out], pre = get('preactivation')
    const [, n, h, w] = input.shape
    const patch = [], slice = []
    let total = 0, channelSum = 0
    for (let c = 0; c < n; c++) for (let dy = 0; dy < 5; dy++) for (let dx = 0; dx < 5; dx++) {
      const p = input.values[((c * h + y + dy) * w) + x + dx]
      const k = weights.values[((out * n + c) * 5 + dy) * 5 + dx]
      total += p * k
      if (c === inputChannel) { patch.push(p); slice.push(k); channelSum += p * k }
    }
    assert.deepEqual(await matrix('Input patch'), patch)
    assert.deepEqual(await matrix('Kernel weights'), slice)
    if (n > 1) assert.ok(Math.abs(await result('Input channel ' + inputChannel + ' contribution') - channelSum) < 1e-7)
    const reference = pre.values[(out * pre.shape[2] + y) * pre.shape[3] + x]
    const z = await result('Sum + bias')
    assert.ok(Math.abs(z - (total + bias)) < 1e-7)
    assert.ok(Math.abs(await result('PyTorch before ReLU') - reference) < 1e-7)
    assert.ok(Math.abs(z - reference) < 2e-6)
    const stride = name === 'conv1' ? 1 : 2, size = name === 'conv1' ? 5 : 14
    const img = await kernel.getByRole('img', { name: 'Padded grayscale input' }).boundingBox()
    const box = await kernel.locator('.lenet-footprint').boundingBox()
    assert.ok(Math.abs(box.x - img.x - x * stride * img.width / 32) < 1)
    assert.ok(Math.abs(box.y - img.y - y * stride * img.height / 32) < 1)
    assert.ok(Math.abs(box.width - size * img.width / 32) < 1)
    assert.ok(Math.abs(box.height - size * img.height / 32) < 1)
    return { expected: total + bias, actual: reference }
  }
  await figure.getByRole('img', { name: /^conv1 activation/ }).click({ position: { x: 1, y: 1 } })
  assert.equal(await row.inputValue(), '0')
  assert.equal(await col.inputValue(), '0')
  await channel.selectOption('5')
  await check('conv1', 5, 0, 0, 0)
  await col.press('End')
  await check('conv1', 5, 0, 27, 0)
  await layer.selectOption({ label: 'conv2' })
  await channel.selectOption('3')
  const center = await check('conv2', 3, 5, 5, 0)
  checkReference(t, 'LeNet-5 · digit 7, conv2[3,5,5] before ReLU', center.expected, center.actual, 2e-6)
  await kernel.getByRole('combobox', { name: 'Input channel' }).selectOption('5')
  await check('conv2', 3, 5, 5, 5)
  await row.press('End')
  await col.press('End')
  await check('conv2', 3, 9, 9, 5)
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await kernel.evaluate(el => el.scrollWidth <= el.clientWidth))
  await layer.selectOption({ label: 'pool2' })
  assert.equal(await kernel.count(), 0)
  assert.equal(frames.length, 1)
})

test('LeNet layer lessons and feature maps follow the selected layer and input digit', async t => {
  const page = await studio(t)
  page.setDefaultTimeout(15000)
  const frames = []
  page.on('websocket', ws => ws.on('framereceived', ({ payload }) => {
    if (Buffer.isBuffer(payload)) frames.push(decodeFrame(Uint8Array.from(payload).buffer))
  }))
  await page.getByLabel('Algorithm catalog').selectOption('lenet-5')
  const lesson = page.getByRole('region', { name: 'Selected layer lesson' })
  const table = page.getByRole('table', { name: 'LeNet layer shapes' })
  const figure = page.getByRole('figure', { name: 'Feature maps' })
  const preview = page.getByRole('img', { name: 'Padded grayscale input' })
  const layerSelect = figure.getByLabel('Feature layer')
  const channelSelect = figure.getByRole('combobox', { name: 'Channel', exact: true })
  const output = lesson.locator('output')
  const lessonShape = label => lesson.getByText(label, { exact: true }).locator('+ dd').innerText()
  const bothRuns = []
  for (const [digit, fixture] of [[7, 'seven'], [0, 'zero']]) {
    await page.getByLabel('Mode / dataset').selectOption({ label: 'Digit ' + digit + ' · local grayscale image' })
    const pixels = readFileSync(new URL('../../tests/fixtures/lenet-' + fixture + '.pgm', import.meta.url), 'utf8')
      .replace(/#[^\r\n]*/g, '').trim().split(/\s+/).slice(4).map(Number)
    const padded = Array.from({ length: 32 * 32 }, (_, i) => {
      const y = Math.floor(i / 32) - 2, x = i % 32 - 2
      return x >= 0 && x < 28 && y >= 0 && y < 28 ? pixels[y * 28 + x] : 0
    })
    const previewPixels = () => preview.evaluate(canvas =>
      Array.from(canvas.getContext('2d').getImageData(0, 0, 32, 32).data).filter((_, i) => i % 4 === 0))
    assert.deepEqual(await previewPixels(), padded)
    assert.equal(await figure.count(), 0)
    assert.equal(await output.count(), 0)
    assert.equal(await table.locator('tbody tr').last().locator('td').last().innerText(), '—')
    assert.equal(await page.locator('.lenet-logits').count(), 0)
    await button(table, 'pool2').click()
    assert.equal(await lessonShape('Expected output'), '1 × 16 × 5 × 5')
    await button(page, 'Run model').click()
    await finished(page)
    const { tensors } = frames.at(-1)
    const report = JSON.parse(new TextDecoder().decode(tensors[0].values))
    const tensor = id => tensors.find(t => t.tensorId === id)
    const raw = tensor(report.convolutions.conv1.input).values
    assert.deepEqual(Array.from(raw, value => Math.round((value + 1) * 127.5)), padded)
    assert.deepEqual(await previewPixels(), padded)
    assert.equal(await layerSelect.locator('option:checked').innerText(), 'pool2')
    await page.getByRole('tab', { name: 'Math' }).click()
    for (const [layer, selectFrom] of [['conv1', table], ['pool1', lesson], ['conv2', layerSelect],
      ['relu2', lesson], ['pool2', table]]) {
      if (selectFrom === layerSelect) await layerSelect.selectOption({ label: layer })
      else await button(selectFrom, layer).click()
      assert.equal(await button(table, layer).getAttribute('aria-pressed'), 'true')
      assert.equal(await button(lesson, layer).getAttribute('aria-pressed'), 'true')
      assert.equal(await layerSelect.locator('option:checked').innerText(), layer)
      assert.equal(await channelSelect.inputValue(), '0')
      const record = report.layers.find(l => l.name === layer)
      const formula = await lesson.locator('.katex annotation').textContent()
      assert.ok(formula.includes(layer.startsWith('conv') ? '\\sum' : layer.startsWith('pool') ? '2r+u' : '\\max(0,'))
      assert.equal(await lessonShape('PyTorch output'), record.shape.join(' × '))
      const [, channels, h, w] = record.shape
      const channel = layer === 'pool2' ? 1 : channels - 1
      await channelSelect.selectOption(String(channel))
      await figure.getByRole('img', { name: layer + ' activation heatmap, channel ' + channel
        + ', ' + h + ' rows by ' + w + ' columns' }).waitFor()
      await lesson.getByText('Digit ' + digit + ' · Channel ' + channel + ', row ' + Math.floor(h / 2)
        + ', column ' + Math.floor(w / 2)).waitFor()
      assert.ok(Math.abs(Number(await output.innerText()) - record.center_values[channel]) < 1e-7)
      if (layer.startsWith('pool')) {
        const beforeReLU = tensor(report.convolutions[layer === 'pool1' ? 'conv1' : 'conv2'].preactivation)
        const [, , sourceH, sourceW] = beforeReLU.shape
        const start = (channel * sourceH + 2 * Math.floor(h / 2)) * sourceW + 2 * Math.floor(w / 2)
        const window = [0, 1, sourceW, sourceW + 1].map(offset => Math.max(0, beforeReLU.values[start + offset]))
        const rounded = n => Number(n.toFixed(5))
        assert.equal(Math.max(...window), record.center_values[channel])
        assert.ok((await lesson.getByLabel('Pooling window').innerText()).includes(
          'max(' + window.map(rounded).join(', ') + ') ≈ ' + rounded(Math.max(...window))))
      }
      if (layer === 'conv2') {
        await figure.getByLabel('Output row').press('Home')
        const value = tensor(report.convolutions.conv2.preactivation).values[channel * h * w + Math.floor(w / 2)]
        assert.ok(Math.abs(Number(await output.innerText()) - value) < 1e-7)
        assert.deepEqual(await previewPixels(), padded)
      }
    }
    await page.getByRole('tab', { name: 'Pseudocode' }).click()
    assert.match(await activeLine(page).innerText(), /pool2 · 2 × 2 max pool/)
    await page.getByText('Output logits · 10 digits').click()
    const scores = tensor(report.logits_id).values
    assert.deepEqual(await page.locator('.lenet-logits dd').allTextContents(), Array.from(scores, n => n.toFixed(5)))
    bothRuns.push({ maps: report.layers.filter(l => l.tensor_id !== undefined).map(l => tensor(l.tensor_id).values),
      scores, weights: tensor(report.convolutions.conv1.weights).values })
  }
  assert.equal(frames.length, 2)
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await lesson.evaluate(el => el.scrollWidth <= el.clientWidth))
  assert.deepEqual(bothRuns[0].weights, bothRuns[1].weights)
  assert.notDeepEqual(bothRuns[0].scores, bothRuns[1].scores)
  bothRuns[0].maps.forEach((map, i) => assert.notDeepEqual(map, bothRuns[1].maps[i]))
})

test('LeNet acceptance: rewind the digit pair from the backend cache and release the heatmap on exit', async t => {
  const page = await studio(t)
  const packets = [], commands = []
  let runSocket
  page.on('websocket', ws => {
    runSocket = ws
    ws.on('framesent', ({ payload }) => commands.push(JSON.parse(payload)))
    ws.on('framereceived', ({ payload }) => { if (Buffer.isBuffer(payload)) packets.push(payload) })
  })
  await page.evaluate(() => {
    const proto = WebGL2RenderingContext.prototype
    const create = proto.createTexture, remove = proto.deleteTexture
    const allocated = new Set(), released = new Set()
    proto.createTexture = function () {
      const texture = create.call(this)
      if (texture && this.canvas.closest('.lenet-maps')) allocated.add(texture)
      return texture
    }
    proto.deleteTexture = function (texture) {
      remove.call(this, texture)
      if (allocated.has(texture) && !this.isTexture(texture)) released.add(texture)
    }
    window.lenetTextures = () => [allocated.size, released.size]
  })

  const catalog = page.getByLabel('Algorithm catalog')
  await catalog.selectOption('lenet-5')
  await page.getByLabel('Mode / dataset').selectOption({ label: 'Digit sequence · 7 → 0' })
  const lesson = page.getByRole('region', { name: 'Selected layer lesson' })
  const map = page.getByRole('figure', { name: 'Feature maps' })
  await button(lesson, 'pool2').click()
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(packets.length, 2)
  const frames = packets.map(p => decodeFrame(Uint8Array.from(p).buffer))
  assert.deepEqual(frames.map(f => f.stepId), [0, 1])
  assert.equal(frames[0].sessionId, frames[1].sessionId)
  await map.getByRole('combobox', { name: 'Channel', exact: true }).selectOption('1')
  await page.getByText('Output logits · 10 digits').click()

  async function checkImage(step, digit) {
    await page.locator('.playback-caption output').getByText('Step ' + step + ' / 1').waitFor()
    await lesson.getByText('Digit ' + digit + ' · Channel 1, row 2, column 2').waitFor()
    const { tensors } = frames[step]
    const report = JSON.parse(new TextDecoder().decode(tensors[0].values))
    const tensor = id => tensors.find(t => t.tensorId === id)
    const source = report.layers.find(l => l.name === 'pool2')
    assert.ok(Math.abs(Number(await lesson.locator('output').innerText()) - source.center_values[1]) < 1e-7)
    const input = tensor(report.convolutions.conv1.input)
    const preview = page.getByRole('img', { name: 'Padded grayscale input' })
    assert.deepEqual(await preview.evaluate(canvas =>
      Array.from(canvas.getContext('2d').getImageData(0, 0, 32, 32).data).filter((_, i) => i % 4 === 0)),
      Array.from(input.values, v => Math.round((v + 1) * 127.5)))
    assert.deepEqual(await page.locator('.lenet-logits dd').allTextContents(),
      Array.from(tensor(report.logits_id).values, v => v.toFixed(5)))
    const pixels = await canvasPixels(map.getByRole('img', { name: /^pool2 activation heatmap, channel 1/ }))
    const colors = await pixels.evaluate(({ data, width, height }) => Array.from({ length: 25 }, (_, i) => {
      const x = Math.floor((i % 5 + .5) * width / 5), y = Math.floor((Math.floor(i / 5) + .5) * height / 5)
      const offset = 4 * (y * width + x)
      return Array.from(data.slice(offset, offset + 3))
    }))
    await pixels.dispose()
    const stops = [[31, 50, 103], [36, 147, 137], [249, 218, 112]]
    tensor(source.tensor_id).values.slice(25, 50).forEach((code, i) => {
      const t = 2 * code / 255, j = Math.min(1, Math.floor(t))
      assert.ok(colors[i].every((v, c) => Math.abs(v - (stops[j][c] + (t - j) * (stops[j + 1][c] - stops[j][c]))) < 2))
    })
  }
  await checkImage(1, 0)
  await button(page, 'Step back').click()
  await checkImage(0, 7)
  assert.equal(packets.length, 3)
  assert.ok(packets[2].equals(packets[0]))
  assert.equal(commands.filter(c => c.type === 'START').length, 1)
  assert.deepEqual(commands.filter(c => c.type === 'GET_SNAPSHOT').map(c => [c.session_id, c.step_id]),
    [[frames[0].sessionId, 0]])
  const [created, deleted] = await page.evaluate(() => window.lenetTextures())
  assert.ok(created >= 2 && created > deleted)
  const closed = runSocket.waitForEvent('close')
  await catalog.selectOption('pca')
  await closed
  await page.getByRole('region', { name: 'PCA', exact: true }).waitFor()
  await page.waitForFunction(() => { const [n, d] = window.lenetTextures(); return n === d })
  assert.ok(commands.some(c => c.type === 'CANCEL' && c.session_id === frames[0].sessionId))
  assert.equal(await map.count(), 0)
  await catalog.selectOption('lenet-5')
  await page.getByLabel('Mode / dataset').selectOption({ label: 'Digit sequence · 7 → 0' })
  await page.getByLabel('Image history').waitFor()
  assert.equal(await page.locator('.playback-caption output').innerText(), 'No steps yet')
  assert.equal(await map.count(), 0)
})

test('Core accuracy · Vanilla Transformer runs the saved encoder–decoder example and shows the reference masks and outputs', async t => {
  const ref = JSON.parse(readFileSync(new URL('../../tests/fixtures/transformer-reference.json', import.meta.url), 'utf8'))
  const page = await studio(t)
  const packets = []
  page.on('websocket', ws => ws.on('framereceived', ({ payload }) => {
    if (Buffer.isBuffer(payload)) packets.push(decodeFrame(Uint8Array.from(payload).buffer))
  }))
  await page.getByLabel('Algorithm catalog').selectOption('vanilla-transformer')
  const view = page.getByRole('region', { name: 'Transformer forward pass' })
  await view.waitFor()
  for (const [label, ids] of [['Encoder input', ref.source_ids], ['Decoder input', ref.decoder_ids]]) {
    const tokens = view.getByRole('list', { name: label }).getByRole('listitem')
    assert.deepEqual(await tokens.allTextContents(), ids.map(id => ref.vocabulary[id] + ' ID ' + id))
  }
  assert.equal(await view.getByRole('table').count(), 0)
  await button(page, 'Run model').click()
  await finished(page)
  await view.getByRole('status').filter({ hasText: 'match the CPU reference' }).waitFor()
  assert.equal(packets.length, 1)
  const tensor = id => packets[0].tensors.find(item => item.tensorId === id)
  assert.deepEqual(Array.from(tensor(1).values), ref.source_ids)
  assert.deepEqual(Array.from(tensor(2).values), ref.decoder_ids)
  for (const [index, key, label] of [[3, 'encoder', 'Encoder self-attention'], [4, 'decoder', 'Decoder self-attention'],
    [5, 'cross', 'Decoder cross-attention']]) {
    await view.getByRole('combobox', { name: 'Mask', exact: true }).selectOption(key)
    const table = view.getByRole('table', { name: label + ' mask' })
    assert.deepEqual(await table.locator('td').allTextContents(), ref.masks[key].flat().map(v => v ? 'Blocked' : 'Open'))
    assert.deepEqual(Array.from(tensor(index).values), ref.masks[key].flat())
  }
  for (const [index, key, label] of [[6, 'encoder_memory', 'Encoder memory'], [7, 'decoder_hidden', 'Decoder hidden states'],
    [8, 'logits', 'Decoder logits']]) {
    await view.getByLabel('Output matrix').selectOption(key)
    const values = await view.getByRole('table', { name: label }).locator('td').evaluateAll(cells => cells.map(td => Number(td.title)))
    assert.deepEqual(values, Array.from(tensor(index).values))
    const expected = ref.outputs[key].flat()
    assert.equal(values.length, expected.length)
    assert.ok(values.every((v, i) => Math.abs(v - expected[i]) <= ref.absolute_tolerance))
    if (key === 'logits') {
      const red = ref.vocabulary.indexOf('red')
      const lastRow = ref.decoder_ids.length - 1
      checkReference(t, 'Vanilla Transformer · final decoder logit for red', ref.outputs.logits[lastRow][red],
        values[lastRow * ref.vocabulary.length + red], ref.absolute_tolerance)
    }
  }
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await view.evaluate(el => el.scrollWidth <= el.clientWidth))
})

test('Vanilla Transformer inspects each head and checks masked attention rows from one frame', async t => {
  const page = await studio(t)
  const packets = []
  page.on('websocket', ws => ws.on('framereceived', ({ payload }) => {
    if (Buffer.isBuffer(payload)) packets.push(decodeFrame(Uint8Array.from(payload).buffer))
  }))
  await page.getByLabel('Algorithm catalog').selectOption('vanilla-transformer')
  await button(page, 'Run model').click()
  await finished(page)
  const view = page.getByRole('region', { name: 'Attention by head' })
  await view.getByText('Projected Q, K and V').click()
  const table = view.getByRole('table', { name: 'Attention weights for selected query' })
  const tensor = id => packets[0].tensors.find(item => item.tensorId === id)
  for (const [family, start, maskId] of [['encoder', 9, 3], ['decoder', 13, 4], ['cross', 17, 5]]) {
    await page.getByRole('combobox', { name: 'Mask', exact: true }).selectOption(family)
    const [heads, queries, keys] = tensor(start + 3).shape
    for (let head = 0; head < heads; head++) {
      await view.getByRole('combobox', { name: 'Head', exact: true }).selectOption(String(head))
      for (const [i, name] of ['Q', 'K', 'V'].entries()) {
        const { shape: [, rows, width], values } = tensor(start + i)
        const actual = await view.getByRole('table', { name: name + ' projection' }).locator('td')
          .evaluateAll(cells => cells.map(cell => Number(cell.title)))
        assert.deepEqual(actual, Array.from(values.subarray(head * rows * width, (head + 1) * rows * width)))
      }
      for (const query of [0, 1, queries - 1]) {
        await view.getByRole('combobox', { name: 'Query token', exact: true }).selectOption(String(query))
        await view.getByRole('status').filter({ hasText: 'Row matches PyTorch.' }).waitFor()
        const offset = (head * queries + query) * keys
        const rows = await table.locator('tbody tr').evaluateAll(rows => rows.map(row =>
          [row.cells[1].textContent, Number(row.cells[2].title), Number(row.cells[3].title)]))
        assert.equal(rows.length, keys)
        for (const [i, [mask, recorded, computed]] of rows.entries()) {
          const blocked = tensor(maskId).values[query * keys + i] === 1
          assert.equal(mask, blocked ? 'Blocked' : 'Open')
          assert.equal(recorded, tensor(start + 3).values[offset + i])
          assert.ok(Math.abs(computed - recorded) <= 1e-6)
          if (blocked) assert.deepEqual([recorded, computed], [0, 0])
        }
        const sums = await table.locator('tfoot td').evaluateAll(cells => cells.map(cell => Number(cell.title)))
        assert.equal(sums.length, 2)
        assert.ok(sums.every(sum => Math.abs(sum - 1) <= 1e-6))
      }
    }
  }
  assert.equal(packets.length, 1)
})

test('Vanilla Transformer beam widths and highlighted matrix cells follow the selected query and head', async t => {
  const page = await studio(t)
  const frames = []
  page.on('websocket', ws => ws.on('framereceived', ({ payload }) => {
    if (Buffer.isBuffer(payload)) frames.push(decodeFrame(Uint8Array.from(payload).buffer))
  }))
  await page.getByLabel('Algorithm catalog').selectOption('vanilla-transformer')
  await button(page, 'Run model').click()
  await finished(page)
  const figure = page.getByRole('figure', { name: 'Token attention beams' })
  const matrix = page.getByRole('table', { name: 'Attention weight matrix' })
  for (const [family, id, head, query] of [
    ['decoder', 16, 0, 1], ['decoder', 16, 1, 1], ['decoder', 16, 1, 0],
    ['encoder', 12, 0, 4], ['cross', 20, 1, 2],
  ]) {
    await page.getByRole('combobox', { name: 'Mask', exact: true }).selectOption(family)
    await page.getByRole('combobox', { name: 'Head', exact: true }).selectOption(String(head))
    const token = figure.getByRole('button').nth(query)
    await token.click()
    assert.equal(await token.getAttribute('aria-pressed'), 'true')
    assert.equal(await page.getByRole('combobox', { name: 'Query token', exact: true }).inputValue(), String(query))
    const { shape: [, queries, keys], values } = frames[0].tensors.find(t => t.tensorId === id)
    const offset = head * queries * keys
    const fullMatrix = Array.from(values.subarray(offset, offset + queries * keys))
    assert.deepEqual(await matrix.locator('td').evaluateAll(cells => cells.map(td => Number(td.title))), fullMatrix)
    const row = fullMatrix.slice(query * keys, (query + 1) * keys)
    const selected = matrix.locator('tbody tr[aria-current=true]')
    assert.equal(await selected.getByRole('rowheader').innerText(), await token.innerText())
    assert.deepEqual(await selected.locator('td').evaluateAll(cells => cells.map(td => !!td.querySelector('strong'))),
      row.map(w => w === Math.max(...row)))

    const widths = await attentionBeamWidths(figure, keys)
    for (const [i, weight] of row.entries()) {
      assert.ok(Math.abs(widths[i] - weight * 24) <= 2, 'Beam width must track the recorded weight')
      if (weight === 0) assert.equal(widths[i], 0)
    }
    assert.equal(widths.indexOf(Math.max(...widths)), row.indexOf(Math.max(...row)))
  }
  assert.equal(frames.length, 1)
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await figure.evaluate(el => el.scrollWidth <= el.clientWidth))
  const canvas = await figure.getByRole('img').elementHandle()
  await page.getByLabel('Algorithm catalog').selectOption('k-means')
  await page.waitForFunction(el => !el.isConnected && el.getContext('webgl2').isContextLost(), canvas)
  await canvas.dispose()
})

test('Vanilla Transformer keeps all five calculation steps and MDX formulas on the same attention row', async t => {
  const { vocabulary } = JSON.parse(readFileSync(new URL('../../tests/fixtures/transformer-reference.json', import.meta.url), 'utf8'))
  const page = await studio(t)
  const frames = []
  page.on('websocket', ws => ws.on('framereceived', ({ payload }) => {
    if (Buffer.isBuffer(payload)) frames.push(decodeFrame(Uint8Array.from(payload).buffer))
  }))
  await page.getByLabel('Algorithm catalog').selectOption('vanilla-transformer')
  await page.getByRole('tab', { name: 'Math', exact: true }).click()
  const lesson = page.getByRole('region', { name: 'Attention formula' })
  const calc = page.getByRole('region', { name: 'Attention calculation' })
  await lesson.waitFor()
  assert.equal(await lesson.locator('output').count(), 0)
  await button(page, 'Run model').click()
  await finished(page)

  function close(actual, expected) {
    assert.equal(actual.length, expected.length)
    actual.forEach((v, i) => assert.ok(v === expected[i] || Math.abs(v - expected[i]) < 1e-6, v + ' vs ' + expected[i]))
  }
  const stages = [
    ['dot', 'Dot products', 'Q_{id}K_{jd}'], ['scale', 'Scale scores', 'sqrt'],
    ['mask', 'Apply mask', 'infty'], ['softmax', 'Softmax', 'exp'], ['value', 'Combine values', 'V_{jd}'],
  ]
  const tensor = id => frames[0].tensors.find(t => t.tensorId === id)
  for (const [family, base, maskId, head, q, origin] of [
    ['decoder', 13, 4, 0, 1, 'decoder input embeddings'],
    ['cross', 17, 5, 1, 2, 'K and V come from encoder memory'],
    ['encoder', 9, 3, 0, 4, 'encoder input embeddings'],
  ]) {
    await page.getByRole('combobox', { name: 'Mask', exact: true }).selectOption(family)
    await page.getByRole('combobox', { name: 'Head', exact: true }).selectOption(String(head))
    await page.getByRole('figure', { name: 'Token attention beams' }).getByRole('button').nth(q).click()
    const queryTokens = tensor(family === 'encoder' ? 1 : 2).values
    const selection = 'Head ' + head + ' · Query ' + q + ' · ' + vocabulary[queryTokens[q]]
    assert.ok((await lesson.innerText()).includes(selection))
    assert.ok((await calc.innerText()).includes(origin))
    assert.equal(await lesson.getByRole('combobox').inputValue(), family === 'decoder' ? 'dot' : 'value')
    const { shape: [, queries, width], values: Q } = tensor(base)
    const { shape: [, keys], values: K } = tensor(base + 1)
    const V = tensor(base + 2).values, A = tensor(base + 3).values
    const offset = (head * queries + q) * keys
    const weights = Array.from(A.subarray(offset, offset + keys))
    const axis = Array.from({ length: width }, (_, d) => d)
    const dots = weights.map((_, k) => axis.reduce((sum, d) =>
      sum + Q[(head * queries + q) * width + d] * K[(head * keys + k) * width + d], 0))
    const scaled = dots.map(v => v / Math.sqrt(width))
    const masked = scaled.map((v, k) => tensor(maskId).values[q * keys + k] ? -Infinity : v)
    const products = weights.map((w, k) => axis.map(d => w * V[(head * keys + k) * width + d]))
    const output = axis.map(d => products.reduce((sum, row) => sum + row[d], 0))
    const expected = [dots, scaled, masked, weights, output]
    const names = Array.from(tensor(family === 'decoder' ? 2 : 1).values, (id, i) => i + ' · ' + vocabulary[id])
    for (const [i, [id, label, tex]] of stages.entries()) {
      const choice = calc.getByRole('button', { name: (i + 1) + '. ' + label, exact: true })
      if (i % 2 === 0) await choice.click()
      else await lesson.getByRole('combobox').selectOption(id)
      assert.equal(await choice.getAttribute('aria-pressed'), 'true')
      assert.equal(await lesson.getByRole('combobox').inputValue(), id)
      assert.ok((await lesson.locator('annotation').first().textContent()).includes(tex))
      const table = calc.getByRole('table', { name: label + ' calculation' })
      assert.deepEqual(await table.locator('tbody th').allTextContents(), names)
      const cells = table.locator(id === 'value' ? 'tfoot td' : 'tbody td:last-child')
      const values = await cells.evaluateAll(items => items.map(td => Number(td.title)))
      close(values, expected[i])
      assert.equal(await lesson.locator('output').innerText(),
        '[' + values.map(n => n === -Infinity ? '−∞' : n.toFixed(4)).join(', ') + ']')
      if (id === 'value') {
        const terms = await table.locator('tbody tr').evaluateAll(rows =>
          rows.map(r => Array.from(r.querySelectorAll('td')).slice(2).map(td => Number(td.title))))
        terms.forEach((row, k) => close(row, products[k]))
      }
    }
  }
  assert.equal(frames.length, 1)
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await calc.evaluate(el => el.scrollWidth <= el.clientWidth))
})

test('Vanilla Transformer acceptance: rewind decoder prefixes and match causal masks, beams and logits to each frame', async t => {
  const ref = JSON.parse(readFileSync(new URL('../../tests/fixtures/transformer-reference.json', import.meta.url), 'utf8'))
  const page = await studio(t)
  const frames = [], commands = []
  page.on('websocket', ws => {
    ws.on('framesent', ({ payload }) => commands.push(JSON.parse(payload)))
    ws.on('framereceived', ({ payload }) => {
      if (Buffer.isBuffer(payload)) frames.push(decodeFrame(Uint8Array.from(payload).buffer))
    })
  })
  await page.getByLabel('Algorithm catalog').selectOption('vanilla-transformer')
  await page.getByLabel('Mode / dataset').selectOption({ label: 'Replay decoder prefixes · red fox runs' })
  const history = page.getByRole('group', { name: 'Playback' })
  const scene = page.getByRole('region', { name: 'Transformer forward pass' })
  const figure = scene.getByRole('figure', { name: 'Token attention beams' })
  await page.getByRole('tab', { name: 'Math', exact: true }).click()
  const lesson = page.getByRole('region', { name: 'Attention formula' })
  await lesson.getByRole('combobox').selectOption('softmax')
  await button(page, 'Run model').click()
  await finished(page)
  assert.deepEqual(frames.map(f => f.stepId), [0, 1, 2, 3])

  async function verify(step, head, query) {
    await history.getByText('Step ' + step + ' / 3', { exact: true }).waitFor()
    const tensor = id => frames[step].tensors.find(t => t.tensorId === id)
    const ids = Array.from(tensor(2).values)
    assert.deepEqual(ids, ref.decoder_ids.slice(0, step + 1))
    assert.deepEqual(await scene.getByRole('list', { name: 'Decoder input' }).getByRole('listitem').allTextContents(),
      ids.map(id => ref.vocabulary[id] + ' ID ' + id))
    assert.equal(await scene.getByRole('combobox', { name: 'Query token', exact: true }).inputValue(), String(query))
    assert.equal(await scene.getByRole('combobox', { name: 'Head', exact: true }).inputValue(), String(head))
    const n = ids.length, start = head * n * n
    const weights = Array.from(tensor(16).values.subarray(start, start + n * n))
    const mask = Array.from(tensor(4).values)
    for (let r = 0; r < n; r++) {
      for (let k = r + 1; k < n; k++) {
        assert.equal(mask[r * n + k], 1)
        assert.equal(weights[r * n + k], 0)
      }
    }
    const matrix = scene.getByRole('table', { name: 'Attention weight matrix' })
    const numbers = cells => cells.evaluateAll(items => items.map(td => Number(td.title)))
    assert.deepEqual(await numbers(matrix.locator('td')), weights)
    assert.deepEqual(await scene.getByRole('table', { name: 'Decoder self-attention mask' }).locator('td').allTextContents(),
      mask.map(m => m ? 'Blocked' : 'Open'))
    const row = weights.slice(query * n, (query + 1) * n)
    assert.deepEqual(await numbers(matrix.locator('tr[aria-current=true] td')), row)
    const widths = await attentionBeamWidths(figure, n)
    row.forEach((w, i) => {
      assert.ok(Math.abs(widths[i] - 24 * w) <= 2)
      if (w === 0) assert.equal(widths[i], 0)
    })
    assert.equal(await lesson.locator('output').innerText(), '[' + row.map(w => w.toFixed(4)).join(', ') + ']')
    assert.deepEqual(await numbers(scene.getByRole('table', { name: 'Decoder logits' }).locator('td')), Array.from(tensor(8).values))
    await scene.getByText(/Token IDs, masks and outputs match the CPU reference/).waitFor()
  }

  await verify(3, 0, 3)
  await scene.getByRole('combobox', { name: 'Head', exact: true }).selectOption('1')
  await figure.getByRole('button').nth(1).click()
  await verify(3, 1, 1)
  for (const step of [2, 1, 0]) {
    await button(history, 'Step back').click()
    await verify(step, 1, Math.min(1, step))
  }
  await button(history, 'Step forward').click()
  await verify(1, 1, 1)
  await button(history, 'Play').click()
  await verify(3, 1, 1)
  assert.equal(commands.filter(c => c.type === 'START').length, 1)
  assert.equal(frames.length, 4)
})

test('PyTorch reports the executing device and one activation per layer on each run', async t => {
  const page = await studio(t)
  const probe = page.getByRole('region', { name: 'PyTorch device and layers' })
  const rows = probe.locator('tbody tr')
  for (let run = 0; run < 2; run++) {
    await button(probe, 'Check PyTorch').click()
    const status = probe.getByRole('status')
    await status.filter({ hasNotText: 'Running the sample network…' }).waitFor({ timeout: 60000 })
    assert.equal(await status.innerText(), 'Forward pass complete.')
    assert.match(await probe.innerText(), /PyTorch \d+\.\d+\S* · Device (?:cuda:\d+|mps(?::\d+)?|cpu)\b/)
    assert.match(await probe.innerText(), /Input 2 × 2/)
    assert.deepEqual(await rows.allInnerTexts(), [
      'hidden\tLinear\t2 × 3\t1', 'relu\tReLU\t2 × 3\t1', 'output\tLinear\t2 × 1\t1',
    ])
  }
})

test('activation heatmap shows the PyTorch matrices on a shared color scale', async t => {
  const page = await studio(t)
  await button(page, 'Check PyTorch').click()
  const layer = page.getByRole('combobox', { name: 'Activation layer' })
  await layer.waitFor({ timeout: 60000 })
  const canvas = page.locator('.heatmap-plane canvas')
  for (const [index, name, matrix] of [
    ['0', 'hidden', [[2, 1, 3], [-1, 3, 2]]],
    ['1', 'relu', [[2, 1, 3], [0, 3, 2]]],
    ['2', 'output', [[1], [4]]],
  ]) {
    await layer.selectOption(index)
    await page.getByRole('img', { name: new RegExp('^' + name + ' activation heatmap') }).waitFor()
    assert.deepEqual(await page.locator('.heatmap-scale span').allTextContents(), ['-1', '4'])
    const pixels = await canvasPixels(canvas)
    const rgb = await pixels.evaluate(({ width, height, data }, cols) => {
      const cells = []
      for (let row = 0; row < 2; row++) for (let col = 0; col < cols; col++) {
        const x = Math.floor((col + 0.5) * width / cols), y = Math.floor((row + 0.5) * height / 2)
        cells.push([...data.subarray(4 * (y * width + x), 4 * (y * width + x) + 3)])
      }
      return cells
    }, matrix[0].length)
    await pixels.dispose()
    // Reference colors for integer values -1 through 4 on the shared scale.
    const colors = [[31, 50, 103], [33, 89, 117], [35, 128, 130], [79, 161, 132], [164, 190, 122], [249, 218, 112]]
    matrix.flat().forEach((value, i) => assert.ok(rgb[i].every((v, c) => Math.abs(v - colors[value + 1][c]) <= 2),
      name + ' cell ' + i + ' has RGB ' + rgb[i]))
  }
})

test('tensor scene samples the selected channel and releases its GPU textures', async t => {
  const page = await studio(t)
  const result = await page.evaluate(async () => {
    const { mountTensorScene, tensorRange } = await import('/src/core/scene/tensorScene.ts')
    const host = document.createElement('div')
    document.body.append(host)
    const scene = mountTensorScene(host)
    const gl = host.querySelector('canvas').getContext('webgl2')
    const created = [], deleted = new Set()
    const create = gl.createTexture.bind(gl), remove = gl.deleteTexture.bind(gl)
    gl.createTexture = () => {
      const handle = create()
      created.push(handle)
      return handle
    }
    gl.deleteTexture = tex => { deleted.add(tex); remove(tex) }
    const frames = []
    function read(tensor, channel, range) {
      scene.draw(tensor, channel, range, 'Reference matrix')
      const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight
      const pixels = new Uint8Array(w * h * 4)
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels)
      const cells = []
      for (let y = h - 1; y >= 0; y--) for (let x = 0; x < w; x++) {
        const i = 4 * (y * w + x)
        cells.push([...pixels.subarray(i, i + 3)])
      }
      frames.push(cells)
    }
    const packed = { shape: [2, 2, 3], dtype: 'u8', minmax: [-1, 1],
      values: new Uint8Array([0, 255, 0, 255, 0, 255, 255, 255, 0, 0, 0, 255]) }
    read(packed, 0, [-1, 3])
    const first = created.at(-1)
    read(packed, 1, [-1, 3])
    const releasedOnSwitch = deleted.has(first) && !gl.isTexture(first)
    const half = { shape: [1, 3], dtype: 'u16', values: new Uint16Array([0xbc00, 0x3c00, 0x4200]) }
    read(half, 0, tensorRange(half))
    const floats = { shape: [1, 3], dtype: 'f32', values: new Float32Array([3, -1, 1]) }
    read(floats, 0, tensorRange(floats))
    const constant = { shape: [1, 2], dtype: 'f32', values: new Float32Array([7, 7]) }
    read(constant, 0, tensorRange(constant))
    scene.dispose()
    const releasedOnExit = created.length >= 5 && created.every(tex => deleted.has(tex)) && !host.childElementCount
    host.remove()
    return { frames, releasedOnSwitch, releasedOnExit }
  })
  const low = [31, 50, 103], mid = [36, 147, 137], high = [249, 218, 112]
  assert.deepEqual(result.frames, [
    [low, mid, low, mid, low, mid], [mid, mid, low, low, low, mid], [low, mid, high], [high, low, mid], [mid, mid],
  ])
  assert.ok(result.releasedOnSwitch)
  assert.ok(result.releasedOnExit)
})

test('Core accuracy · MLP records matching losses and activations, then clears and reproduces a cancelled run', async t => {
  const page = await studio(t)
  const runs = new Map()
  page.on('websocket', socket => socket.on('framereceived', ({ payload }) => {
    if (!Buffer.isBuffer(payload)) return
    const frame = decodeFrame(Uint8Array.from(payload).buffer)
    if (!runs.has(frame.sessionId)) runs.set(frame.sessionId, [])
    runs.get(frame.sessionId).push(frame)
  }))
  await page.locator('.studio-heading select').selectOption('mlp')
  const model = page.getByRole('region', { name: 'Multilayer Perceptron (MLP)', exact: true })
  const result = page.getByRole('region', { name: 'MLP training checkpoint' })
  const layer = result.getByRole('combobox', { name: 'Activation layer' })
  const epoch = result.locator('dt').filter({ hasText: /^Epoch$/ }).locator('+ dd')
  const losses = result.getByRole('img', { name: 'Binary cross-entropy by epoch' }).locator('polyline')
  const waitEpoch = value => epoch.getByText(String(value), { exact: true }).waitFor({ timeout: 60000 })
  const chartLength = async () => (await losses.getAttribute('points')).trim().split(/\s+/).length

  await page.locator('.playback select').selectOption('0.25')
  await button(page, 'Run model').click()
  await waitEpoch(10)
  await button(page, 'Pause').click()
  await layer.selectOption('2')
  await result.getByRole('img', { name: /^output activation heatmap/ }).waitFor()
  await button(model, 'Cancel run').click()
  await page.locator('.work-status').getByText('Canceled', { exact: true }).waitFor()
  assert.equal(await result.count(), 0)
  assert.equal(await page.locator('.playback-caption output').innerText(), 'No steps yet')

  await button(page, 'Restart from step 0').click()
  await waitEpoch(0)
  assert.equal(await chartLength(), 1)
  assert.equal(await layer.inputValue(), '0')
  assert.equal(await page.locator('.playback-caption output').innerText(), 'Step 0 / 0')
  await button(page, 'Step forward').click()
  await waitEpoch(10)
  assert.equal(await chartLength(), 2)
  const [oldRun, newRun] = [...runs.values()]
  assert.equal(runs.size, 2)
  for (const step of [0, 1]) {
    const current = newRun[step], previous = oldRun[step]
    assert.equal(current.stepId, step)
    assert.deepEqual(current.tensors.map(t => t.shape), [[step + 1, 2], [16, 4], [16, 4], [16, 1], [16, 2], [4, 3], [1, 5]])
    current.tensors.forEach((t, i) => assert.ok(t.values.every((v, j) => Math.abs(v - previous.tensors[i].values[j]) < 1e-5)))
  }
  const lossAt10 = await metric(page, 'Binary cross-entropy')
  assert.equal(lossAt10, newRun[1].tensors[0].values.at(-1).toFixed(5))
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Play').click()
  await finished(page)
  await waitEpoch(80)
  assert.equal(await metric(page, 'Correct predictions'), '16/16')
  assert.ok(Number(await metric(page, 'Binary cross-entropy')) < 0.05)
  const { dataset } = JSON.parse(readFileSync(new URL('../../tests/fixtures/mlp-xor.json', import.meta.url), 'utf8'))
  const final = newRun.at(-1).tensors
  const history = final.find(tensor => tensor.tensorId === 0).values
  const logits = final.find(tensor => tensor.tensorId === 3).values
  assert.equal(history.at(-2), 80)
  assert.equal(logits.length, dataset.length)
  const meanLoss = dataset.reduce((sum, [, , label], i) => {
    const signed = label === 1 ? -logits[i] : logits[i]
    return sum + Math.max(0, signed) + Math.log1p(Math.exp(-Math.abs(signed)))
  }, 0) / dataset.length
  checkReference(t, 'MLP · XOR mean binary cross-entropy at epoch 80', meanLoss, history.at(-1), 1e-6)
  assert.equal(await chartLength(), 9)
  await setRange(page.locator('#timeline'), 1)
  await waitEpoch(10)
  assert.equal(await metric(page, 'Binary cross-entropy'), lossAt10)
  assert.equal(await chartLength(), 2)

  await page.getByRole('combobox', { name: 'Mode / dataset' }).selectOption('1')
  assert.equal(await result.count(), 0)
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(await chartLength(), 81)
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await result.evaluate(el => el.scrollWidth <= el.clientWidth))
  const bounds = await result.locator('canvas').boundingBox()
  assert.ok(Math.abs(bounds.height / bounds.width - 4) < 0.05, '16 × 4 activation cells remain square')
})

test('MLP grid, selected point and heatmap follow the layer and replayed epoch', async t => {
  const page = await studio(t)
  const frames = new Map()
  page.on('websocket', socket => socket.on('framereceived', ({ payload }) => {
    if (Buffer.isBuffer(payload)) {
      const frame = decodeFrame(Uint8Array.from(payload).buffer)
      frames.set(frame.stepId, frame)
    }
  }))
  await page.getByRole('combobox', { name: 'Algorithm catalog' }).selectOption('mlp')
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  const fold = page.getByRole('figure', { name: 'Layer space' })
  const layer = fold.getByRole('combobox', { name: 'Activation layer' })
  const point = fold.getByRole('combobox', { name: 'Training point' })
  const projection = fold.getByRole('combobox', { name: 'Projection' })
  const readout = fold.getByLabel('Selected point coordinates')
  const grid = fold.locator('.fold-grid polyline')
  const selected = fold.locator('.fold-selected')

  // The XOR points are on grid intersections. Point 7 is vertex (16, 4) on the 20-interval grid.
  await fold.locator('.fold-point').nth(6).click()
  assert.equal(await point.inputValue(), '6')
  async function checkSelection(step, tensorId) {
    const tensor = frames.get(step).tensors.find(t => t.tensorId === tensorId)
    const vector = Array.from(tensor.values.slice(6 * tensor.shape[1], 7 * tensor.shape[1]))
    assert.deepEqual((await readout.getAttribute('title')).split(', ').map(Number), vector)
    const text = vector.map(v => new Intl.NumberFormat('en-US', { maximumFractionDigits: 5 }).format(v))
    assert.equal(await readout.innerText(), '(' + text.join(', ') + ')')
    const dot = await selected.evaluate(el => [el.cx.baseVal.value, el.cy.baseVal.value])
    for (const [path, vertex] of [[4, 16], [17, 4]]) {
      const actual = await grid.nth(path).evaluate((el, i) => {
        const p = el.points.getItem(i)
        return [p.x, p.y]
      }, vertex)
      assert.ok(Math.hypot(actual[0] - dot[0], actual[1] - dot[1]) < 0.003, 'grid intersects its captured activation')
    }
  }
  const paths = []
  for (const [option, tensorId, name] of [['3', 4, 'input'], ['0', 1, 'hidden'], ['1', 2, 'tanh'], ['2', 3, 'output']]) {
    await layer.selectOption(option)
    await page.getByRole('img', { name: new RegExp('^' + name + ' activation heatmap') }).waitFor()
    await checkSelection(8, tensorId)
    paths.push(await grid.first().getAttribute('points'))
  }
  assert.equal(new Set(paths).size, 4)
  const outputRows = await grid.evaluateAll(lines => lines.flatMap(line => Array.from(line.points, p => p.y)))
  assert.equal(new Set(outputRows).size, 1, 'all logits lie on a single axis')

  await layer.selectOption('1')
  await projection.selectOption('3D')
  await checkSelection(8, 2)
  const initialAngle = await grid.first().getAttribute('points')
  await setRange(fold.getByRole('slider', { name: 'Rotate layer space' }), 110)
  const rotated = await grid.first().getAttribute('points')
  assert.notEqual(initialAngle, rotated)
  await checkSelection(8, 2)
  await setRange(page.locator('#timeline'), 0)
  await page.locator('.playback-caption output').getByText('Step 0 / 8', { exact: true }).waitFor()
  await checkSelection(0, 2)
  assert.notEqual(await grid.first().getAttribute('points'), rotated)
  await setRange(page.locator('#timeline'), 8)
  await checkSelection(8, 2)
  assert.equal(await grid.first().getAttribute('points'), rotated)
  await point.selectOption('15')
  assert.match(await fold.locator('.fold-readout').innerText(), /Point 16/)
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await fold.evaluate(el => el.scrollWidth <= el.clientWidth))
})

test('MLP acceptance: pause a fresh XOR run and explain the hidden grid with the highlighted formula', async t => {
  const page = await studio(t)
  await page.getByRole('combobox', { name: 'Algorithm catalog' }).selectOption('mlp')
  const tab = name => page.getByRole('tab', { name, exact: true }).click()
  await tab('Math')
  const formulas = page.getByRole('group', { name: 'Layer formulas' })
  assert.equal(await formulas.locator('button:disabled .katex').count(), 4)
  const worked = page.getByRole('region', { name: 'Worked point' })
  const fold = page.getByRole('figure', { name: 'Layer space' })
  const layer = fold.getByRole('combobox', { name: 'Activation layer' })
  const point = fold.getByRole('combobox', { name: 'Training point' })
  const coords = async () => (await fold.getByLabel('Selected point coordinates').getAttribute('title')).split(', ').map(Number)
  const expression = () => worked.locator('.mlp-substitution').innerText()
  const numbers = async () => [...(await expression()).matchAll(/-?\d+\.\d+/g)].map(match => Number(match[0]))
  const checkStage = async (name, option) => {
    assert.equal(await button(formulas, name).getAttribute('aria-pressed'), 'true')
    assert.equal(await formulas.locator('[aria-pressed=true]').count(), 1)
    assert.equal(await layer.inputValue(), option)
  }
  // Measure each drawn grid line's maximum deviation from the straight line between its endpoints.
  const bend = () => fold.locator('.fold-grid polyline').evaluateAll(lines => Math.max(...lines.flatMap(line => {
    const vertices = Array.from(line.points), first = vertices[0], last = vertices.at(-1)
    const dx = last.x - first.x, dy = last.y - first.y
    return vertices.map(p => Math.abs(dx * (p.y - first.y) - dy * (p.x - first.x)) / (Math.hypot(dx, dy) || 1))
  })))
  await page.locator('.playback select').selectOption('0.25')
  await button(page, 'Run model').click()
  await worked.getByText('Point 1 · Epoch 0', { exact: true }).waitFor({ timeout: 60000 })
  await worked.getByText('Point 1 · Epoch 10', { exact: true }).waitFor()
  await button(page, 'Pause').click()
  await point.selectOption('6')
  await worked.getByText('Point 7 · Epoch 10', { exact: true }).waitFor()
  await checkStage('Hidden · affine', '0')
  const [h] = await coords()
  const affineText = await expression()
  assert.match(affineText, /h₁ ≈ .* · .* − /)
  const [w1, w2, x1, x2, biasMagnitude, displayedH] = await numbers()
  assert.ok(Math.abs(w1 * x1 + w2 * x2 - biasMagnitude - h) < 0.00003)
  assert.ok(Math.abs(displayedH - h) < 0.00001)
  assert.ok(await bend() < 0.001, 'affine grid lines stay straight')

  await button(formulas, 'Tanh · activation').click()
  await checkStage('Tanh · activation', '1')
  const [a] = await coords()
  assert.ok(Math.abs(a - Math.tanh(h)) < 1e-6)
  const [tanhInput, tanhResult] = await numbers()
  assert.ok(Math.abs(tanhInput - h) < 0.00001 && Math.abs(tanhResult - a) < 0.00001)
  assert.ok(await bend() > 0.1, 'tanh bends the grid at the same epoch')
  await tab('Pseudocode')
  assert.match(await activeLine(page).innerText(), /Apply tanh.*Epoch 10/s)
  await layer.selectOption('0')
  assert.match(await activeLine(page).innerText(), /four affine maps.*Epoch 10/s)
  await button(page, 'Step back').click()
  await worked.getByText('Point 7 · Epoch 0', { exact: true }).waitFor()
  assert.notEqual(await expression(), affineText)
  await button(page, 'Step forward').click()
  await worked.getByText('Point 7 · Epoch 10', { exact: true }).waitFor()
  assert.equal(await expression(), affineText)

  await tab('Math')
  await button(formulas, 'Standardized input').click()
  assert.match(await expression(), /r = \(0\.6, -0\.6\) → x/)
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Play').click()
  await finished(page)
  await button(formulas, 'Output · logit').click()
  await worked.getByText('Point 7 · Epoch 80', { exact: true }).waitFor()
  assert.match(await worked.innerText(), /predicted class 1, and its training label is 1/)
  assert.equal(await metric(page, 'Correct predictions'), '16/16')
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await worked.evaluate(el => el.scrollWidth <= el.clientWidth))

  await button(page, 'Restart from step 0').click()
  await worked.getByText('Point 1 · Epoch 0', { exact: true }).waitFor()
  await checkStage('Hidden · affine', '0')
  await button(page.getByRole('region', { name: 'Multilayer Perceptron (MLP)', exact: true }), 'Cancel run').click()
  await worked.waitFor({ state: 'detached' })
  assert.equal(await formulas.locator('[aria-pressed=true]').count(), 0)
})

test('Ridge / Lasso shares observations, updates both coefficients and clears a fit on mode change', async t => {
  const page = await studio(t)
  const catalog = page.getByLabel('Algorithm catalog')
  await catalog.selectOption('ridge-lasso')
  const scene = page.locator('.regularized-fit')
  const mode = page.getByLabel('Mode / dataset')
  const penalty = page.getByRole('slider', { name: 'Penalty α' })
  const predictions = scene.locator('tbody td:last-child')
  const samples = scene.locator('tbody td:not(:last-child)')
  await scene.getByText('Observations and predictions').waitFor()
  const original = await samples.allTextContents()
  assert.deepEqual(original, ['-1', '-1', '-2.25', '-1', '1', '-1.75', '1', '-1', '1.75', '1', '1', '2.25'])

  async function checkFit(alpha, weights, expected, mse) {
    await scene.getByText('α = ' + alpha, { exact: true }).waitFor()
    await finished(page)
    assert.deepEqual(await scene.locator('.weight-bar:last-child span').allTextContents(), weights)
    assert.deepEqual(await scene.locator('.weight-bar:not(:last-child) span').allTextContents(), ['2', '0.25'])
    assert.deepEqual(await predictions.allTextContents(), expected)
    assert.equal(await metric(page, 'Intercept b'), '0')
    assert.equal(await metric(page, 'Mean squared error'), mse)
  }

  await button(page, 'Run model').click()
  await checkFit(1, ['1.6', '0.2'], ['-1.8', '-1.4', '1.4', '1.8'], '0.1625')
  await setRange(penalty, 0)
  await checkFit(0, ['2', '0.25'], ['-2.25', '-1.75', '1.75', '2.25'], '0')

  await mode.selectOption({ label: 'Lasso · L1 penalty' })
  await scene.getByText('Lasso coefficients').waitFor()
  assert.deepEqual(await samples.allTextContents(), original)
  assert.deepEqual(await predictions.allTextContents(), ['—', '—', '—', '—'])
  await button(page, 'Run model').click()
  await checkFit(1, ['1', '0'], ['-1', '-1', '1', '1'], '1.0625')
  await setRange(penalty, 0.2)
  await checkFit(0.2, ['1.8', '0.05'], ['-1.85', '-1.75', '1.75', '1.85'], '0.08')
  await penalty.press('ArrowRight')
  await checkFit(0.25, ['1.75', '0'], ['-1.75', '-1.75', '1.75', '1.75'], '0.125')
  await page.getByRole('tab', { name: 'Math' }).click()
  await page.getByRole('tabpanel').getByText(/half the mean squared error/).waitFor()
  assert.equal(await page.locator('.katex-error').count(), 0)
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await scene.evaluate(el => el.scrollWidth <= el.clientWidth))
  await catalog.selectOption('linear-regression')
  await page.getByRole('slider', { name: 'Learning rate' }).waitFor()
  assert.equal(await scene.count(), 0)
})

test('Ridge / Lasso links each formula to its constraint and keeps the solution on the boundary', async t => {
  const page = await studio(t)
  await page.getByLabel('Algorithm catalog').selectOption('ridge-lasso')
  const mode = page.getByLabel('Mode / dataset')
  const slider = page.getByRole('slider', { name: 'Penalty α' })
  const plot = page.locator('.constraint-plot')
  const region = plot.locator('.constraint-region')
  const ridge = button(page, 'L2 constraint')
  const lasso = button(page, 'L1 constraint')
  const openMath = () => page.getByRole('tab', { name: 'Math' }).click()
  const change = async value => {
    await setRange(slider, value)
    await page.locator('.weight-chart').getByText('α = ' + value, { exact: true }).waitFor()
    await finished(page)
  }
  const point = name => plot.locator(name).evaluate(el => [el.cx.baseVal.value, el.cy.baseVal.value])
  const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-4, a + ' differs from ' + b)
  await openMath()
  assert.ok(await ridge.isDisabled())
  assert.equal(await lasso.count(), 0)
  await button(page, 'Run model').click()
  await finished(page)
  const [x0, y0] = await point('.ols-point')
  const scale = x0 / 2
  assert.ok(scale > 0)
  near(y0, -0.25 * scale)
  const [x, y] = await point('.fit-point')
  near(x, 1.6 * scale)
  near(y, -0.2 * scale)
  near(Number(await region.locator('circle').getAttribute('r')), Math.hypot(x, y))
  near(Number(await plot.locator('.error-contour').getAttribute('rx')), Math.hypot(x - x0, y - y0))
  const opacity = () => region.evaluate(el => Number(getComputedStyle(el).fillOpacity))
  const unselected = await opacity()
  await ridge.click()
  assert.ok(await opacity() > unselected)
  assert.equal(await button(page, 'Highlight L2 disk').getAttribute('aria-pressed'), 'true')
  await change(0)
  assert.deepEqual(await point('.fit-point'), [x0, y0])
  assert.equal(await plot.locator('.error-contour').count(), 0)
  assert.equal(await ridge.getAttribute('aria-pressed'), 'true')
  await button(page, 'Highlight L2 disk').click()
  assert.equal(await ridge.getAttribute('aria-pressed'), 'false')
  await ridge.click()

  await mode.selectOption({ label: 'Lasso · L1 penalty' })
  await openMath()
  assert.equal(await plot.count(), 0)
  assert.equal(await ridge.count(), 0)
  assert.ok(await lasso.isDisabled())
  await change(0.2)
  assert.equal(await lasso.getAttribute('aria-pressed'), 'false')
  assert.deepEqual(await point('.ols-point'), [x0, y0])
  const [u, v] = await point('.fit-point')
  near(u, 1.8 * scale)
  near(v, -0.05 * scale)
  const corners = () => region.locator('polygon').evaluate(el => Array.from(el.points, p => [p.x, p.y]))
  const diamond = await corners()
  near(diamond[0][0], Math.abs(u) + Math.abs(v))
  await lasso.click()
  assert.ok(await opacity() > unselected)
  await change(0.25)
  const r = 1.75 * scale
  assert.deepEqual(await corners(), [[r, 0], [0, -r], [-r, 0], [0, r]])
  assert.deepEqual(await point('.fit-point'), [r, 0])
  await change(2)
  assert.deepEqual(await point('.fit-point'), [0, 0])
  assert.equal(await region.locator('polygon').count(), 0)
  assert.equal(await region.locator('.origin-halo').count(), 1)
  assert.equal(await button(page, 'Highlight L1 diamond').getAttribute('aria-pressed'), 'true')
  await lasso.click()
  assert.equal(await opacity(), unselected)
  assert.equal(await page.locator('.katex-error').count(), 0)
})

test('Ridge / Lasso acceptance: shortcuts, keyboard and pseudocode follow the correlated fit', async t => {
  const page = await studio(t)
  await page.getByLabel('Algorithm catalog').selectOption('ridge-lasso')
  const mode = page.getByLabel('Mode / dataset')
  const code = page.getByRole('tab', { name: 'Pseudocode' })
  const slider = page.getByRole('slider', { name: 'Penalty α' })
  const quick = value => button(page, 'Set Penalty α to ' + value)
  const summary = page.locator('.fit-summary')
  const sliderTop = () => slider.evaluate(input => input.getBoundingClientRect().top + window.scrollY)
  const check = async (alpha, weights) => {
    await page.locator('.weight-chart').getByText('α = ' + alpha, { exact: true }).waitFor()
    await finished(page)
    assert.equal(await slider.inputValue(), String(alpha))
    assert.deepEqual(await page.locator('.weight-bar:last-child span').allTextContents(), weights)
    assert.deepEqual(await summary.locator('div span:first-child').allTextContents(),
      ['w₁ = ' + weights[0], 'w₂ = ' + weights[1]])
    assert.equal(await metric(page, 'Intercept b'), '3')
  }

  await mode.selectOption({ label: 'Lasso · Correlated features' })
  await code.click()
  await quick(0.45).waitFor()
  const initialTop = await sliderTop()
  await quick(0.45).click()
  await check(0.45, ['0.075', '-1.0875'])
  assert.match(await activeLine(page).innerText(), /sign\(ρ\)/)
  assert.equal(await summary.locator('[data-zero=true]').count(), 0)
  await slider.press('ArrowRight')
  await check(0.5, ['0', '-1'])
  assert.equal(await quick(0.5).getAttribute('aria-pressed'), 'true')
  assert.deepEqual(await summary.locator('[data-zero=true] span').allTextContents(), ['w₁ = 0', '|ρ| = 0.5 ≤ 0.5'])
  assert.deepEqual(await page.locator('.regularized-fit tbody td:last-child').allTextContents(), ['4', '2', '4', '2'])
  assert.equal(await metric(page, 'Mean squared error'), '0.8125')
  assert.equal(await sliderTop(), initialTop)
  await slider.press('Home')
  await check(0, ['0.75', '-1.875'])
  assert.match(await activeLine(page).innerText(), /If α = 0/)
  assert.equal(await sliderTop(), initialTop)
  await slider.press('End')
  await check(4, ['0', '0'])
  assert.equal(await summary.locator('[data-zero=true]').count(), 2)

  await mode.selectOption({ label: 'Ridge · Correlated features' })
  await code.click()
  assert.equal(await slider.inputValue(), '1')
  assert.equal(await activeLine(page).count(), 0)
  await quick(0.5).click()
  await check(0.5, ['0.57831', '-1.59036'])
  assert.match(await activeLine(page).innerText(), /identity matrix/)
  assert.doesNotMatch(await summary.innerText(), /ρ/)
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await page.locator('.plugin-page').evaluate(el => el.scrollWidth <= el.clientWidth))
})

test('Ridge / Lasso coalesces penalty changes and discards a delayed fit after switching sessions', async t => {
  const page = await studio(t)
  await installFrameDelay(page)
  const updates = []
  page.on('websocket', ws => ws.on('framesent', ({ payload }) => {
    const command = JSON.parse(payload)
    if (command.type === 'UPDATE_PARAMS') updates.push(command.params)
  }))
  const catalog = page.getByLabel('Algorithm catalog')
  await catalog.selectOption('ridge-lasso')
  await page.getByLabel('Mode / dataset').selectOption({ label: 'Lasso · L1 penalty' })
  const code = page.getByRole('tab', { name: 'Pseudocode' })
  await code.click()
  await button(page, 'Set Penalty α to 0.2').click()
  await finished(page)
  const summary = page.locator('.fit-summary')
  assert.match(await summary.innerText(), /w₂ = 0.05/)
  await page.locator('[name=alpha]').evaluate(input => {
    window.holdFrames = true
    const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set
    for (const value of [0.1, 4, 0.8, 0, 0.25]) {
      set.call(input, String(value))
      input.dispatchEvent(new Event('input', { bubbles: true }))
    }
  })
  await page.waitForFunction(() => window.held.length === 1)
  assert.deepEqual(updates, [{ mode: 'lasso', alpha: 0.25 }])
  assert.equal(await page.locator('.scene-stage').getAttribute('data-previous'), 'true')
  assert.match(await summary.innerText(), /w₂ = 0.05/)
  await page.evaluate(() => { window.holdFrames = false; window.held[0]() })
  await finished(page)
  assert.deepEqual(await summary.locator('[data-zero=true] span').allTextContents(), ['w₂ = 0', '|ρ| = 0.25 ≤ 0.25'])

  await page.evaluate(() => { window.holdFrames = true })
  await button(page, 'Set Penalty α to 2').click()
  await page.waitForFunction(() => window.held.length === 2)
  await catalog.selectOption('pca')
  await page.evaluate(() => { window.holdFrames = false })
  await button(page, 'Run model').click()
  await finished(page)
  await catalog.selectOption('ridge-lasso')
  await code.click()
  assert.equal(await page.locator('.constraint-plot').count(), 0)
  await button(page, 'Run model').click()
  await finished(page)
  await page.evaluate(() => window.held[1]())
  assert.match(await summary.innerText(), /Ridge fit · α = 1/)
  assert.deepEqual(await page.locator('.weight-bar:last-child span').allTextContents(), ['1.6', '0.2'])
  assert.equal(await page.locator('.constraint-plot polygon').count(), 0)
})

test('Core accuracy · Engine 1: run all five catalog entries in one Studio tab', async t => {
  const page = await studio(t)
  const catalog = page.locator('.studio-heading select')
  const mode = page.locator('.mode-select select')
  const tab = name => page.getByRole('tab', { name, exact: true }).click()
  let lastFrame
  page.on('websocket', socket => socket.on('framereceived', ({ payload }) => {
    if (Buffer.isBuffer(payload)) lastFrame = decodeFrame(Uint8Array.from(payload).buffer)
  }))
  const run = async (finalStep = 0) => {
    await page.locator('.work-status').filter({ hasText: 'Ready' }).waitFor()
    assert.equal(await page.locator('.metrics dd').count(), 0)
    lastFrame = undefined
    await button(page, 'Run model').click()
    await finished(page)
    assert.equal(lastFrame?.stepId, finalStep)
    return lastFrame.tensors
  }
  const checkPredictions = async (label, expected, total) => {
    const score = await metric(page, 'Correct predictions')
    const match = /^(\d+)\/(\d+)$/.exec(score)
    assert.ok(match, label + ' reports a count and a dataset size')
    assert.equal(Number(match[2]), total, label)
    checkReference(t, label, expected, Number(match[1]))
  }

  await catalog.selectOption('linear-regression')
  await page.locator('.playback select').selectOption('4')
  const linear = await run(40)
  checkReference(t, 'Linear regression · fitted slope at step 40', 2, linear.find(tensor => tensor.tensorId === 2).values[0], 2e-6)
  assert.equal(await metric(page, 'Slope w'), '2.00000')
  assert.equal(await metric(page, 'Intercept b'), '1.00000')
  await tab('Math')
  const linearPlot = page.getByRole('img', { name: /regression line/ })
  const fittedLine = await linearPlot.screenshot()
  await button(page, 'Slope w').click()
  assert.ok(!fittedLine.equals(await linearPlot.screenshot()), 'slope triangle is drawn on the fitted line')
  await tab('Pseudocode')
  assert.match(await activeLine(page).innerText(), /final update.*Step 40/s)

  await mode.selectOption('1')
  await page.locator('.playback select').selectOption('4')
  await run(40)
  await checkPredictions('Logistic regression · correct predictions out of 10 at step 40', 10, 10)
  const logisticPlot = page.getByRole('img', { name: /Two-class data/ })
  const fittedBoundary = await logisticPlot.screenshot()
  await tab('Pseudocode')
  await page.getByRole('slider', { name: 'Training history' }).press('Home')
  await activeLine(page).filter({ hasText: 'Step 0' }).waitFor()
  assert.match(await activeLine(page).innerText(), /zero.*log loss/)
  assert.equal(await metric(page, 'Log loss'), Math.log(2).toFixed(4))
  assert.equal(await metric(page, 'Correct predictions'), '5/10')
  assert.ok(!fittedBoundary.equals(await logisticPlot.screenshot()), 'rewinding restores the initial probability plot')

  await catalog.selectOption('svm')
  await mode.selectOption({ label: 'Linear SVM · two moons' })
  await run()
  await checkPredictions('Linear SVM · correct predictions on the 36 two-moons points', 32, 36)
  await mode.selectOption({ label: 'RBF SVM · two moons' })
  await run()
  await checkPredictions('RBF SVM · correct predictions on the 36 two-moons points', 36, 36)
  await button(page, '3D').click()
  const surface = page.getByRole('img', { name: /SVM decision surface/ })
  await tab('Math')
  const beforeFocus = await surface.screenshot()
  await button(page, 'Decision boundary at f = 0').click()
  assert.ok(!beforeFocus.equals(await surface.screenshot()), '3D surface focuses the selected contour')
  await tab('Pseudocode')
  assert.match(await activeLine(page).innerText(), /Draw the boundary and both margins/)

  await catalog.selectOption('cart')
  await run()
  await button(page, 'Point (3, 2), class 2').click()
  const route = page.getByRole('group', { name: 'Point path' })
  assert.deepEqual(await route.getByRole('button').allTextContents(), ['Root node 0', 'Node 2', 'Leaf 4'])
  await tab('Pseudocode')
  const leaf = /return.*class (\d+)/.exec(await activeLine(page).innerText())
  assert.ok(leaf, 'the selected CART leaf reports its predicted class')
  checkReference(t, 'CART · predicted class at (3, 2)', 2, Number(leaf[1]))

  await catalog.selectOption('k-means')
  const kmeans = await run(2)
  const log = page.getByRole('region', { name: 'K-Means iteration log' })
  checkReference(t, 'K-Means · final SSE at iteration 2', 22, kmeans.find(tensor => tensor.tensorId === 3).values[0])
  assert.equal(await log.locator('dd').innerText(), '22')
  await page.getByRole('slider', { name: 'Training history' }).press('ArrowLeft')
  await log.getByRole('heading', { name: 'Iteration 1' }).waitFor()
  assert.equal(await log.locator('dd').innerText(), '37')
  await tab('Pseudocode')
  await button(page, 'Update centers').click()
  await log.locator('.kmeans-plot svg[aria-busy="false"]').waitFor()
  assert.equal(await log.locator('.kmeans-update-group circle').count(), 4)
  assert.match(await activeLine(page).innerText(), /Average the points/)

  await catalog.selectOption('pca')
  await mode.selectOption({ label: '8 points in 3D · Spread in three directions' })
  const pca = await run()
  const ratios = pca.find(tensor => tensor.tensorId === 4).values
  checkReference(t, 'PCA · fraction of variance retained by PC1 and PC2', 0.8, ratios[0] + ratios[1], 1e-7)
  const plot = page.getByRole('figure', { name: 'PCA projection' })
  await plot.getByRole('slider', { name: 'Projection progress' }).press('End')
  assert.deepEqual(await plot.locator('dd').allTextContents(),
    ['(-28, -1, -7)', '(-18, -6, -17)', '(-18, -6, -17)', '0'])
  await tab('Pseudocode')
  await button(page, 'Explained variance ratio').click()
  assert.match(await activeLine(page).innerText(), /Divide λ₁ \+ λ₂/)
  assert.match(await page.locator('.pca-substitution').innerText(), /51\.2% \+ 28\.8% = 80%/)
  assert.equal(await page.getByRole('alert').count(), 0)
})

test('Engine 1: a new PCA run clears the previous result and lesson while waiting for its frame', async t => {
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('pca')
  await button(page, 'Run model').click()
  await finished(page)
  await page.getByRole('tab', { name: 'Pseudocode' }).click()
  await activeLine(page).waitFor()
  await page.locator('.workbench').evaluate(root => {
    const observer = new MutationObserver(() => {
      if (root.querySelector('.scene-stage').getAttribute('aria-busy') !== 'true') return
      observer.disconnect()
      window.pendingPcaRun = {
        hasOldPlot: !!root.querySelector('.pca-figure'),
        hasActiveLine: !!root.querySelector('.code-lines [aria-current="step"]'),
        hasOldNumbers: !!root.querySelector('.pca-substitution'),
      }
    })
    observer.observe(root, { subtree: true, attributes: true, childList: true })
  })
  await button(page, 'Run model').click()
  const pending = await page.waitForFunction(() => window.pendingPcaRun)
  assert.deepEqual(await pending.jsonValue(), { hasOldPlot: false, hasActiveLine: false, hasOldNumbers: false })
  await finished(page)
  await activeLine(page).waitFor()
  await page.getByRole('figure', { name: 'PCA projection' }).waitFor()
})

test('PCA reuses the WebGL scene on rerun and releases it on preset and plugin changes', async t => {
  const page = await studio(t)
  const catalog = page.getByLabel('Algorithm catalog')
  const mode = page.getByLabel('Mode / dataset')
  const plot = page.getByRole('img', { name: '3D point cloud and PC1–PC2 plane' })
  async function run() {
    await button(page, 'Run model').click()
    await finished(page)
    await plot.waitFor()
  }
  async function released(canvas) {
    await page.waitForFunction(el => !el.isConnected && el.getContext('webgl2').isContextLost(), canvas)
    await canvas.dispose()
  }
  await catalog.selectOption('pca')
  await mode.selectOption({ label: '8 points in 3D · Spread in three directions' })
  await run()
  const canvas = await plot.elementHandle()
  const original = await plot.screenshot()
  await page.getByLabel('Selected point').selectOption('4')
  await page.getByRole('slider', { name: 'Projection progress' }).press('End')
  assert.ok(!original.equals(await plot.screenshot()), 'the selection and projection changed the scene')
  const counts = await canvas.evaluateHandle(el => {
    const gl = el.getContext('webgl2')
    const calls = { createProgram: 0, createTexture: 0, drawElementsInstanced: 0 }
    for (const name of Object.keys(calls)) {
      const native = gl[name].bind(gl)
      gl[name] = (...args) => { calls[name]++; return native(...args) }
    }
    return calls
  })
  await run()
  assert.ok(await plot.evaluate((el, previous) => el === previous, canvas))
  assert.ok(original.equals(await plot.screenshot()), 'the rerun draws the initial cloud again')
  const calls = await counts.jsonValue()
  await counts.dispose()
  assert.ok(calls.drawElementsInstanced > 0, 'the reused canvas received a new point cloud draw')
  assert.equal(calls.createProgram, 0)
  assert.equal(calls.createTexture, 0)
  await mode.selectOption({ label: '8 points in 3D · One dominant direction' })
  await released(canvas)
  await run()
  const next = await plot.elementHandle()
  await catalog.selectOption('')
  await released(next)
})

test('PCA shows sample variance and signed coordinates in the displayed basis', async t => {
  const { dataset } = JSON.parse(readFileSync(new URL('../../tests/fixtures/pca-3d.json', import.meta.url), 'utf8'))
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('pca')
  await button(page, 'Run model').click()
  await finished(page)
  const results = page.getByRole('region', { name: 'PCA results' })
  assert.equal(await results.locator('strong').innerText(), '(4, -2, 3)')
  const rows = name => results.getByRole('table', { name }).locator('tbody tr')
    .evaluateAll(trs => trs.map(tr => [...tr.cells].map(cell => cell.textContent)))
  const decimal = text => Number(text)
  const triple = text => text.slice(1, -1).split(', ').map(decimal)
  const near = (a, b, tolerance) => assert.ok(Math.abs(a - b) <= tolerance, a + ' ≠ ' + b)
  const basis = await rows('Principal axes')
  assert.deepEqual(basis.map(row => row[0]), ['PC1', 'PC2', 'PC3'])
  assert.deepEqual(basis.map(row => row[3]), ['96%', '3.2%', '0.8%'])
  const axes = basis.map(row => triple(row[1]))
  const directions = [[2, 2, 1], [1, -2, 2], [2, -1, -2]]
  for (const [i, row] of basis.entries()) {
    near(decimal(row[2]), [2160, 72, 18][i] / 7, 0.0001)
    const sign = Math.sign(axes[i][0])
    axes[i].forEach((value, j) => near(value, sign * directions[i][j] / 3, 0.0001))
  }
  const projections = await rows('Projected coordinates by point')
  assert.equal(projections.length, dataset.length)
  for (const [i, [point, ...scores]] of projections.entries()) {
    assert.deepEqual(triple(point), dataset[i])
    const centered = dataset[i].map((value, j) => value - [4, -2, 3][j])
    axes.forEach((axis, j) => {
      const projected = axis.reduce((sum, value, k) => sum + value * centered[k], 0)
      near(decimal(scores[j]), projected, 0.002)
    })
  }
})

test('PCA lesson links the selected point, formulas and scene across both variance distributions', async t => {
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('pca')
  const preset = page.getByRole('combobox', { name: 'Mode / dataset' })
  const comparison = page.getByRole('table', { name: 'Compare variance across the two datasets' })
  const lesson = page.getByRole('tabpanel')
  const example = lesson.locator('.pca-substitution')
  const figure = page.getByRole('figure', { name: 'PCA projection' })
  const canvas = figure.getByRole('img')
  const picker = figure.getByRole('combobox', { name: 'Selected point' })
  const cases = [
    { id: '0', centered: '(16, 14.5, 11)', projected: '(21, 12, 13)', ratios: ['96%', '3.2%', '0.8%'], kept: '99.2%' },
    { id: '1', centered: '(32, -1, 10)', projected: '(26, 2, 23)', ratios: ['51.2%', '28.8%', '20%'], kept: '80%' },
  ]
  for (const sample of cases) {
    await preset.selectOption(sample.id)
    const row = comparison.locator('tbody tr').nth(Number(sample.id))
    assert.deepEqual(await row.locator('td').allTextContents(), [sample.kept, sample.ratios[2]])
    assert.equal(await figure.count(), 0)
    await page.getByRole('tab', { name: 'Math' }).click()
    await lesson.getByText('Run the model to substitute values', { exact: false }).waitFor()
    await button(page, 'Run model').click()
    await finished(page)
    assert.equal(await picker.inputValue(), '0')
    await picker.selectOption('7')
    assert.ok((await example.innerText()).endsWith('= ' + sample.centered + '.'))
    await figure.getByText(/green arrow.*point 8/).waitFor()
    const centeredView = await canvas.screenshot()
    await button(lesson, 'Projection').click()
    const scores = page.getByRole('table', { name: 'Projected coordinates by point' }).locator('tbody tr').nth(7)
    const [z1, z2] = await scores.locator('td').allTextContents()
    assert.ok((await example.innerText()).includes('(' + z1 + ', ' + z2 + ')'))
    assert.ok((await example.innerText()).includes(sample.projected))
    assert.equal(await figure.locator('dd').nth(2).innerText(), sample.projected)
    const projectedView = await canvas.screenshot()
    assert.ok(!centeredView.equals(projectedView), 'projected arrow changes the actual scene')
    await page.getByRole('tab', { name: 'Pseudocode' }).click()
    assert.match(await activeLine(page).innerText(), /Compute zⱼ/)
    await button(lesson, 'Explained variance ratio').click()
    assert.match(await activeLine(page).innerText(), /Compute λⱼ/)
    await page.getByRole('tab', { name: 'Math' }).click()
    assert.equal(await button(lesson, 'Explained variance ratio').getAttribute('aria-pressed'), 'true')
    assert.equal(await lesson.locator('.katex-display').count(), 1)
    const varianceText = await example.innerText()
    assert.ok(varianceText.includes(sample.ratios[0] + ' + ' + sample.ratios[1] + ' = ' + sample.kept))
    assert.ok(varianceText.includes('discarded along PC3 is ' + sample.ratios[2]))
    await figure.getByText(/Each purple segment/).waitFor()
    assert.ok(!projectedView.equals(await canvas.screenshot()), 'variance exposes residuals for the whole cloud')
    assert.equal(await picker.inputValue(), '7')
  }
})

test('PCA projects each selected 3D point onto the plane through the sample mean', async t => {
  const { dataset } = JSON.parse(readFileSync(new URL('../../tests/fixtures/pca-3d.json', import.meta.url), 'utf8'))
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('pca')
  await button(page, 'Run model').click()
  await finished(page)
  const figure = page.getByRole('figure', { name: 'PCA projection' })
  const canvas = figure.getByRole('img')
  const picker = figure.getByRole('combobox', { name: 'Selected point' })
  const mean = [4, -2, 3], normal = [2 / 3, -1 / 3, -2 / 3]
  const tuple = values => '(' + values.map(v => v.toLocaleString('en-US')).join(', ') + ')'
  async function checkPoint(i) {
    const p = dataset[i]
    const distance = p.reduce((sum, value, j) => sum + (value - mean[j]) * normal[j], 0)
    const foot = p.map((v, j) => v - distance * normal[j])
    assert.deepEqual(await figure.locator('dd').allTextContents(),
      [tuple(p), tuple(p), tuple(foot), Math.abs(distance).toLocaleString('en-US')])
  }
  await checkPoint(0)
  const pixels = await canvasPixels(canvas)
  const dot = await pixels.evaluate(({ data, width }) => {
    let point
    const colors = new Set()
    for (let i = 0; i < data.length; i += 4) {
      const [r, g, b] = data.subarray(i, i + 3)
      if (r === 36 && g === 93 && b === 121) point = { x: (i / 4) % width, y: Math.floor(i / 4 / width) }
      if (r === 176 && g === 67 && b === 23) colors.add('selected')
      if (r === 119 && g === 66 && b === 152) colors.add('projection')
    }
    if (colors.size !== 2) throw new Error('Missing original point or projection marker')
    return point
  })
  await pixels.dispose()
  assert.ok(dot, 'rendered cloud has a selectable unselected point')
  await canvas.click({ position: dot })
  const picked = Number(await picker.inputValue())
  assert.notEqual(picked, 0)
  await checkPoint(picked)
  const initialView = await canvas.screenshot()
  const rect = await canvas.boundingBox()
  await page.mouse.move(rect.x + 55, rect.y + 80)
  await page.mouse.down()
  await page.mouse.move(rect.x + 140, rect.y + 110, { steps: 6 })
  await page.mouse.up()
  assert.ok(!initialView.equals(await canvas.screenshot()), 'drag rotates the cloud')
  assert.equal(await picker.inputValue(), String(picked))
  await picker.focus()
  await picker.press('Home')
  for (let i = 0; i < dataset.length; i++) {
    if (i > 0) await picker.press('ArrowDown')
    await checkPoint(i)
  }
  await button(page, 'Run model').click()
  await page.waitForFunction(() => document.querySelector('.pca-picker select')?.value === '0')
  await checkPoint(0)
})

test('PCA scrubs the cloud to its computed plane and plays, pauses and resets locally', async t => {
  const page = await studio(t)
  const starts = []
  page.on('websocket', ws => ws.on('framesent', ({ payload }) => {
    if (typeof payload === 'string' && JSON.parse(payload).type === 'START') starts.push(payload)
  }))
  await page.locator('.studio-heading select').selectOption('pca')
  await button(page, 'Run model').click()
  await finished(page)
  const figure = page.getByRole('figure', { name: 'PCA projection' })
  const slider = figure.getByRole('slider', { name: 'Projection progress' })
  const picker = figure.getByRole('combobox', { name: 'Selected point' })
  const canvas = figure.getByRole('img')
  const values = () => figure.locator('dd').allTextContents()
  // Find the moving dot and its fixed target in the actual WebGL image.
  async function markers() {
    const pixels = await canvasPixels(canvas)
    const centers = await pixels.evaluate(({ data, width }) => {
      const sums = [[0, 0, 0], [0, 0, 0]]
      for (let i = 0; i < data.length; i += 4) {
        const [r, g, b] = data.subarray(i, i + 3)
        const sum = r > 130 && r > 1.6 * g && r > 2 * b ? sums[0]
          : r === 119 && g === 66 && b === 152 ? sums[1] : null
        if (sum) { sum[0] += (i / 4) % width; sum[1] += Math.floor(i / 4 / width); sum[2]++ }
      }
      return sums.map(([x, y, n]) => {
        if (!n) throw new Error('Missing PCA marker')
        return [x / n, y / n]
      })
    })
    await pixels.dispose()
    return centers
  }
  assert.equal(await slider.inputValue(), '0')
  const [origin, foot] = await markers()
  assert.ok(Math.hypot(origin[0] - foot[0], origin[1] - foot[1]) > 5, JSON.stringify({ origin, foot }))
  await slider.scrollIntoViewIfNeeded()
  const track = await slider.boundingBox()
  const cy = track.y + track.height / 2
  await page.mouse.move(track.x + 4, cy)
  await page.mouse.down()
  await page.mouse.move(track.x + track.width / 2, cy, { steps: 8 })
  await page.mouse.up()
  assert.equal(await slider.inputValue(), '50')
  assert.deepEqual(await values(), ['(0, -4.5, -2)', '(-0.5, -4.25, -1.5)', '(-1, -4, -1)', '0.75'])
  const [middle] = await markers()
  for (const j of [0, 1]) assert.ok(Math.abs(middle[j] - (origin[j] + foot[j]) / 2) < 2)

  await slider.press('End')
  const [end] = await markers()
  for (const j of [0, 1]) assert.ok(Math.abs(end[j] - foot[j]) < 2)
  const { dataset } = JSON.parse(readFileSync(new URL('../../tests/fixtures/pca-3d.json', import.meta.url), 'utf8'))
  const triple = p => '(' + p.map(v => v.toLocaleString('en-US')).join(', ') + ')'
  for (const [i, point] of dataset.entries()) {
    await picker.selectOption(String(i))
    const [x, y, z] = point
    const residual = (2 * (x - 4) - (y + 2) - 2 * (z - 3)) / 9
    const target = triple([x - 2 * residual, y + residual, z + 2 * residual])
    assert.deepEqual(await values(), [triple(point), target, target, '0'])
  }
  // Pick a blue point at its moved position, then confirm the orange marker took its place.
  const pixels = await canvasPixels(canvas)
  const blue = await pixels.evaluate(({ data, width }) => {
    for (let i = 0; i < data.length; i += 4) {
      if (data[i] === 36 && data[i + 1] === 93 && data[i + 2] === 121)
        return [(i / 4) % width, Math.floor(i / 4 / width)]
    }
    throw new Error('Missing projected cloud')
  })
  await pixels.dispose()
  await canvas.click({ position: { x: blue[0], y: blue[1] } })
  assert.notEqual(await picker.inputValue(), String(dataset.length - 1))
  const [picked] = await markers()
  assert.ok(Math.hypot(picked[0] - blue[0], picked[1] - blue[1]) < 9)
  await slider.press('Home')
  const [original, current] = await values()
  assert.equal(current, original)
  await button(figure, 'Play projection').click()
  await page.waitForFunction(() => Number(document.querySelector('.pca-slider input').value) > 10)
  await button(figure, 'Pause').click()
  const paused = Number(await slider.inputValue())
  assert.ok(paused > 0 && paused < 100)
  await button(figure, 'Play projection').click()
  await button(figure, 'Replay projection').waitFor()
  assert.equal(await slider.inputValue(), '100')
  await button(figure, 'Replay projection').click()
  await page.waitForFunction(() => Number(document.querySelector('.pca-slider input').value) < 50)
  await slider.press('End')
  await button(figure, 'Replay projection').waitFor()
  assert.equal(starts.length, 1)
  await button(page, 'Run model').click()
  await page.waitForFunction(() => document.querySelector('.pca-slider input')?.value === '0')
  assert.equal(await picker.inputValue(), '0')
})

test('XGBoost plays back the mean, the first split and the remaining errors for a selected point', async t => {
  const page = await studio(t)
  await page.getByLabel('Algorithm catalog').selectOption('xgboost')
  const timeline = page.getByRole('slider', { name: 'Tree iteration' })
  const plot = page.getByRole('group', { name: 'Predictions and targets' })
  const tree = page.locator('.boost-rule')
  const values = page.locator('.boost-inspect dd')
  await page.getByRole('tab', { name: 'Math' }).click()
  const errors = button(page, 'Remaining residual')
  assert.ok(await errors.isDisabled())
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(await timeline.getAttribute('max'), '6')
  assert.equal(await plot.locator('.boost-errors line').count(), 8)
  assert.equal(await page.locator('.katex-error').count(), 0)
  const finalPath = await plot.locator('.boost-fit').getAttribute('d')
  await timeline.press('Home')
  assert.equal(await tree.count(), 0)
  assert.equal(await metric(page, 'Prediction'), '5')
  assert.equal(await metric(page, 'Residual'), '-4')
  const baselinePath = await plot.locator('.boost-fit').getAttribute('d')
  await timeline.press('ArrowRight')
  assert.equal(await plot.locator('.boost-previous').getAttribute('d'), baselinePath)
  assert.deepEqual(await values.allTextContents(), ['5', '-1.2', '3.8', '-2.8'])
  await button(plot, 'Point 5 · x = 4 · y = 7').press('Enter')
  assert.equal(await tree.locator('[data-active=true] b').innerText(), '+1.2')
  assert.deepEqual(await values.allTextContents(), ['5', '+1.2', '6.2', '+0.8'])
  await errors.click()
  assert.equal(await plot.locator('.boost-errors').getAttribute('stroke-width'), '3')
  await page.getByRole('tab', { name: 'Pseudocode' }).click()
  assert.match(await activeLine(page).innerText(), /scaled leaf value/)
  await button(page, 'Step back').click()
  assert.match(await activeLine(page).innerText(), /target mean/)
  assert.equal(await metric(page, 'Residual'), '+2')
  await timeline.press('End')
  assert.equal(await plot.locator('.boost-fit').getAttribute('d'), finalPath)
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await page.locator('.plugin-page').evaluate(el => el.scrollWidth <= el.clientWidth))
})

test('XGBoost applies one change on release, previews the last tree and resets on a new dataset', async t => {
  const page = await studio(t)
  const changes = []
  page.on('websocket', ws => ws.on('framesent', ({ payload }) => {
    const command = JSON.parse(payload)
    if (command.type === 'UPDATE_PARAMS') changes.push(command.params)
  }))
  await page.getByLabel('Algorithm catalog').selectOption('xgboost')
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  const rounds = page.getByRole('slider', { name: 'Boosting rounds' })
  const timeline = page.getByRole('slider', { name: 'Tree iteration' })
  for (const n of [5, 3, 1]) await setRange(rounds, n)
  assert.equal(await page.locator('.work-status').innerText(), 'Awaiting release')
  assert.ok(await button(page, 'Run model').isDisabled())
  assert.equal(await page.locator('.boost-scene h3').innerText(), 'Tree 6 of 6')
  assert.equal(changes.length, 0)
  await rounds.dispatchEvent('pointerup')
  await finished(page)
  assert.deepEqual(changes, [{ rounds: 1, learning_rate: 0.5 }])
  assert.match(await page.locator('.run-feedback').innerText(), /Final step only/)
  assert.equal(await metric(page, 'Prediction'), '3.8')
  await button(page, 'Set Learning rate (η) to 1').click()
  await finished(page)
  assert.equal(await metric(page, 'Prediction'), '2.6')
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(await timeline.getAttribute('min'), '0')
  assert.equal(await timeline.getAttribute('max'), '1')
  assert.equal(await metric(page, 'Prediction'), '2.6')
  await page.getByLabel('Mode / dataset').selectOption({ label: 'A peak between two valleys' })
  assert.equal(await page.locator('.boost-fit').count(), 0)
  assert.equal(await rounds.inputValue(), '6')
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  await timeline.press('Home')
  assert.equal(await metric(page, 'Prediction'), '4')
  assert.equal(await page.locator('.boost-point').count(), 10)
})

test('XGBoost acceptance: the selected leaf, arithmetic and WebSocket predictions agree through round two', async t => {
  const page = await studio(t)
  const frames = []
  page.on('websocket', ws => ws.on('framereceived', ({ payload }) => {
    if (Buffer.isBuffer(payload)) frames.push(decodeFrame(Uint8Array.from(payload).buffer))
  }))
  await page.getByLabel('Algorithm catalog').selectOption('xgboost')
  await page.locator('.playback select').selectOption('4')
  await page.getByRole('tab', { name: 'Math' }).click()
  await button(page, 'Run model').click()
  await finished(page)
  assert.deepEqual(frames.map(frame => frame.stepId), [0, 1, 2, 3, 4, 5, 6])
  // Four samples per leaf. The right residual sum drops from 12 to 7.2.
  const predicted = frames[2].tensors.find(tensor => tensor.tensorId === 1).values
  const expected = [3.08, 3.08, 3.08, 3.08, 6.92, 6.92, 6.92, 6.92]
  const maxError = Math.max(...expected.map((value, i) => Math.abs(predicted[i] - value)))
  checkReference(t, 'XGBoost · max prediction error at tree 2', 0, maxError, 2e-6)

  const timeline = page.getByRole('slider', { name: 'Tree iteration' })
  const example = page.locator('.boost-example')
  const correction = button(page, 'Leaf correction')
  await setRange(timeline, 1)
  await button(page, 'Inspect leaf x ≥ 4').click()
  assert.equal(await page.getByLabel('Inspect point').inputValue(), '4')
  assert.match(await example.innerText(), /P5 · Tree 1 · x ≥ 4.*0.5 × 12 \/ \(4 \+ 1\) ≈ \+1.2/s)
  assert.equal(await correction.getAttribute('aria-pressed'), 'true')
  assert.equal(await page.locator('.boost-member').count(), 4)
  assert.equal(await page.locator('.boost-region').getAttribute('x'), await page.locator('.boost-cut').getAttribute('x1'))
  await timeline.press('ArrowRight')
  assert.deepEqual(await example.locator('b').allTextContents(), [
    '0.5 × 7.2 / (4 + 1) ≈ +0.72', '6.2 + 0.72 ≈ 6.92', '7 − 6.92 ≈ +0.08',
  ])
  await button(page, 'Inspect leaf x < 4').press('Enter')
  assert.match(await example.innerText(), /P1 · Tree 2 · x < 4.*3.8 − 0.72 ≈ 3.08/s)
  await correction.click()
  assert.equal(await page.locator('.boost-member').count(), 0)
  await correction.click()
  await timeline.press('Home')
  assert.equal(await page.locator('.boost-region, .boost-rule, .boost-member').count(), 0)
  assert.match(await example.innerText(), /Starting mean/)
  assert.equal(await page.locator('.katex-error').count(), 0)
})

test('XGBoost shows why one error can grow as overall training RMSE falls', async t => {
  const page = await studio(t)
  await page.getByLabel('Algorithm catalog').selectOption('xgboost')
  await page.getByLabel('Mode / dataset').selectOption({ label: 'A peak between two valleys' })
  await page.getByLabel('Inspect point').selectOption('1')
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  const timeline = page.getByRole('slider', { name: 'Tree iteration' })
  const example = page.locator('.boost-example')
  const rmse = page.locator('.boost-scene header b')
  await setRange(timeline, 1)
  const first = Number(await rmse.innerText())
  assert.match(await example.innerText(), /P2 · x = 1.*Absolute error · 3 → 2/s)
  await timeline.press('ArrowRight')
  assert.ok(Number(await rmse.innerText()) < first)
  assert.match(await example.innerText(), /x < 8.*Absolute error · 2 → 2.361/s)
  await page.getByRole('tab', { name: 'Pseudocode' }).click()
  assert.match(await activeLine(page).innerText(), /Step 2/)
  assert.match(await example.innerText(), /Apply \+0.361/)
  await page.getByRole('tab', { name: 'Math' }).click()
  const rate = page.getByRole('slider', { name: 'Learning rate (η)' })
  await setRange(rate, 0.3)
  assert.match(await example.innerText(), /0.5 ×/)
  await rate.dispatchEvent('pointerup')
  await finished(page)
  assert.match(await example.innerText(), /P2 · Tree 6.*0.3 ×/s)
  await page.setViewportSize({ width: 320, height: 780 })
  assert.ok(await page.locator('.plugin-page').evaluate(el => el.scrollWidth <= el.clientWidth))
})

test('XGBoost drops delayed tree updates after a switch to LeNet and back', async t => {
  const page = await studio(t)
  await installFrameDelay(page)
  const catalog = page.getByLabel('Algorithm catalog')
  await catalog.selectOption('xgboost')
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  await page.evaluate(() => { window.holdFrames = true })
  await button(page, 'Set Learning rate (η) to 1').click()
  await page.waitForFunction(() => window.held.length === 1)
  await catalog.selectOption('lenet-5')
  await page.evaluate(() => { window.holdFrames = false })
  await button(page, 'Run model').click()
  await finished(page)
  await catalog.selectOption('xgboost')
  await page.getByLabel('Mode / dataset').selectOption({ label: 'A peak between two valleys' })
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  await page.getByRole('slider', { name: 'Tree iteration' }).press('Home')
  await page.evaluate(() => window.held[0]())
  assert.equal(await page.locator('.boost-point').count(), 10)
  assert.equal(await metric(page, 'Prediction'), '4')
  assert.match(await page.locator('.boost-example').innerText(), /Initial prediction · 4/)
  assert.equal(await page.locator('.plugin-page [role=alert]').count(), 0)
})

test('DBSCAN acceptance: a closed neighborhood, the isolated point and the merge at epsilon 2', async t => {
  const page = await studio(t)
  await page.getByLabel('Algorithm catalog').selectOption('dbscan')
  const plane = page.getByRole('group', { name: 'DBSCAN point map' })
  const inspector = page.locator('.density-inspector')
  const radius = plane.locator('.density-radius circle')
  await page.getByRole('tab', { name: 'Math' }).click()
  const formula = button(page, 'Epsilon neighborhood')
  assert.ok(await formula.isDisabled())
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(await page.locator('.katex-error').count(), 0)
  assert.deepEqual(await page.locator('.density-scene .metrics dd').allTextContents(), ['2', '3', '8', '1', '0'])
  assert.deepEqual(await page.locator('.density-labels span').allTextContents(), [
    'P1, P2, P3, P4, P5, P6, P7', 'P8, P9, P10, P11', 'P12',
  ])
  assert.equal(await inspector.locator('.density-members').innerText(), 'P1, P2, P3, P4, P5')
  await formula.click()
  assert.equal(await radius.getAttribute('stroke-dasharray'), null)
  const r = Number(await radius.getAttribute('r'))
  const distances = await plane.evaluate(svg => {
    const disk = svg.querySelector('.density-radius circle')
    return [...svg.querySelectorAll('.density-point')].map(g => {
      const { e, f } = g.transform.baseVal[0].matrix
      return Math.hypot(e - disk.cx.baseVal.value, f - disk.cy.baseVal.value)
    })
  })
  assert.ok(distances[0] < 1e-4 && distances.slice(1, 5).every(d => Math.abs(d - r) < 1e-4))
  assert.ok(distances.slice(5).every(d => d > r))
  await button(plane, 'Point 12 · Noise').click()
  assert.equal(await inspector.locator('.density-members').innerText(), 'P12')
  assert.match(await page.locator('.density-example').innerText(), /P12 · Noise.*1 < 4/s)
  await button(page, 'Set Epsilon (ε) to 2').click()
  await finished(page)
  assert.equal(await page.getByLabel('Inspect point').inputValue(), '11')
  assert.ok(Math.abs(Number(await radius.getAttribute('r')) - 2 * r) < 1e-4)
  assert.deepEqual(await page.locator('.density-scene .metrics dd').allTextContents(), ['1', '11', '1', '0', '0'])
  assert.equal(await inspector.locator('strong').innerText(), 'Border · C0')
  assert.equal(await inspector.locator('.density-members').innerText(), 'P6, P9, P12')
  assert.equal(await formula.getAttribute('aria-pressed'), 'true')
  assert.match(await page.locator('.run-feedback').innerText(), /Final step only/)
  await button(page, 'Set Epsilon (ε) to 0.75').click()
  await finished(page)
  assert.equal(await metric(page, 'Clusters'), '0')
  assert.equal(await metric(page, 'Noise'), '12')
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await page.locator('.plugin-page').evaluate(el => el.scrollWidth <= el.clientWidth))
})

test('DBSCAN rewinds expansion in sync with pseudocode and promotes earlier noise to border', async t => {
  const page = await studio(t)
  await page.getByLabel('Algorithm catalog').selectOption('dbscan')
  const mode = page.getByLabel('Mode / dataset')
  const code = page.getByRole('tab', { name: 'Pseudocode' })
  const timeline = page.getByRole('slider', { name: 'Cluster expansion' })
  const heading = page.locator('.density-scene h3')
  await code.click()
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(await timeline.getAttribute('max'), '4')
  assert.match(await activeLine(page).innerText(), /Return labels/)
  await timeline.press('Home')
  assert.equal(await heading.innerText(), 'Start C0 at P1')
  assert.match(await activeLine(page).innerText(), /start a cluster/)
  assert.equal(await metric(page, 'Pending'), '7')
  await timeline.press('ArrowRight')
  assert.equal(await heading.innerText(), 'Expand C0 from P2')
  assert.match(await activeLine(page).innerText(), /Expand from the next queued core point/)
  assert.equal(await page.locator('.density-change').innerText(), 'Added to C0 · P6, P7')
  assert.deepEqual(await page.locator('.density-point[data-changed=true] text').allTextContents(), ['6', '7'])
  await setRange(timeline, 3)
  assert.equal(await heading.innerText(), 'Mark P12 as noise')
  assert.match(await activeLine(page).innerText(), /Mark a non-core point as noise/)

  await mode.selectOption({ label: 'A chain of neighbors' })
  await code.click()
  assert.equal(await page.locator('.density-radius').count(), 0)
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(await metric(page, 'Noise'), '3')
  await button(page, 'Restart from step 0').click()
  await page.getByRole('heading', { name: 'Mark P1 as noise' }).waitFor()
  assert.equal(await page.locator('.density-point').first().getAttribute('data-kind'), 'Noise')
  await button(page, 'Step forward').click()
  await page.getByRole('heading', { name: 'Start C0 at P2' }).waitFor()
  assert.match(await page.locator('.density-change').innerText(), /Noise → border · P1/)
  await button(page, 'Point 1 · Border · C0').press('Enter')
  assert.equal(await page.locator('.density-members').innerText(), 'P1, P2')
  await button(page, 'Step back').click()
  assert.equal(await heading.innerText(), 'Mark P1 as noise')
  await page.getByRole('slider', { name: 'Min samples' }).press('ArrowLeft')
  await finished(page)
  assert.equal(await metric(page, 'Noise'), '0')
  assert.equal(await metric(page, 'Core'), '4')
  assert.equal(await page.locator('.density-labels span').innerText(), 'P1, P2, P3, P4, P5, P6, P7, P8')
})

test('DBSCAN ignores late expansion frames after switching to another engine and back', async t => {
  const page = await studio(t)
  await installFrameDelay(page)
  const catalog = page.getByLabel('Algorithm catalog')
  await catalog.selectOption('dbscan')
  await page.evaluate(() => { window.holdFrames = true })
  await button(page, 'Run model').click()
  await page.waitForFunction(() => window.held.length === 1)
  await catalog.selectOption('lenet-5')
  await page.evaluate(() => { window.holdFrames = false })
  await button(page, 'Run model').click()
  await finished(page)
  await catalog.selectOption('dbscan')
  await page.getByLabel('Mode / dataset').selectOption({ label: 'A chain of neighbors' })
  await button(page, 'Set Epsilon (ε) to 1.5').click()
  await page.waitForFunction(() => document.querySelector('.density-radius'))
  await page.evaluate(() => window.held[0]())
  assert.equal(await page.locator('.density-point').count(), 8)
  assert.match(await page.locator('.density-scene header').innerText(), /ε = 1.5/)
  assert.equal(await page.locator('.density-scene [role=alert]').count(), 0)
})

test('K-Means replays seeded centers, assignments and SSE for each Lloyd iteration', async t => {
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('k-means')
  await button(page, 'Run model').click()
  await finished(page)
  const log = page.getByRole('region', { name: 'K-Means iteration log' })
  const table = log.getByRole('table', { name: 'Cluster centers and labels' })
  async function check(title, sse, rows) {
    await log.getByRole('heading', { name: title, exact: true }).waitFor()
    assert.equal(await log.locator('dd').innerText(), sse)
    assert.deepEqual(await table.locator('tbody tr').evaluateAll(trs =>
      trs.map(tr => [...tr.cells].map(cell => cell.textContent))), rows)
  }
  const firstGroup = '(0, -1) · (0, 1)'
  const lastGroup = '(9, 0) · (12, -2) · (12, 2)'
  const final = [['0', '(1, 0)', firstGroup + ' · (3, 0)'], ['1', '(11, 0)', lastGroup]]
  const first = [['0', '(0, 0)', firstGroup + ' · (3, 0)'], ['1', '(9, 0)', lastGroup]]
  await check('Iteration 2', '22', final)
  await button(page, 'Restart from step 0').click()
  await check('Initialization', '210', [['0', '(0, -1)', firstGroup], ['1', '(3, 0)', '(3, 0) · ' + lastGroup]])
  await button(page, 'Step forward').click()
  await check('Iteration 1', '37', first)
  await button(page, 'Step forward').click()
  await check('Iteration 2', '22', final)
  await button(page, 'Step back').click()
  await check('Iteration 1', '37', first)
})

async function assertKMeansPlot(plot, frame, dataset) {
  const centers = frame.tensors.find(t => t.tensorId === 1).values
  const labels = frame.tensors.find(t => t.tensorId === 2).values
  const drawn = await plot.evaluate(svg => {
    // Infer data coordinates from the printed ticks, independently of the renderer.
    function axis(selector, coordinate) {
      const [a, b] = [...svg.querySelectorAll(selector)].slice(0, 2).map(tick => ({
        value: Number(tick.querySelector('text').textContent.replaceAll(',', '')),
        at: tick.querySelector('line')[coordinate].baseVal.value,
      }))
      const unitsPerPixel = (b.value - a.value) / (b.at - a.at)
      return pixel => a.value + (pixel - a.at) * unitsPerPixel
    }
    const x = axis('.plane-x-tick', 'x1'), y = axis('.plane-y-tick', 'y1')
    const marks = selector => [...svg.querySelectorAll(selector)].map(circle => ({
      x: x(circle.cx.baseVal.value), y: y(circle.cy.baseVal.value), r: circle.r.baseVal.value,
      fill: getComputedStyle(circle).fill, stroke: getComputedStyle(circle).stroke,
    }))
    return { points: marks('.kmeans-point'), centers: marks('.kmeans-center') }
  })
  const near = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-5, `${actual} ≠ ${expected}`)
  assert.equal(drawn.centers.length, centers.length / 2)
  assert.equal(new Set(drawn.centers.map(c => c.stroke)).size, drawn.centers.length)
  drawn.centers.forEach((c, id) => {
    near(c.x, centers[2 * id])
    near(c.y, centers[2 * id + 1])
    assert.equal(c.fill, 'none')
  })
  assert.equal(drawn.points.length, dataset.length)
  drawn.points.forEach((p, i) => {
    near(p.x, dataset[i][0])
    near(p.y, dataset[i][1])
    const center = drawn.centers[labels[i]]
    assert.equal(p.fill, center.stroke)
    assert.ok(p.r < center.r)
  })
}

test('K-Means plots runner centers and cluster colors at the paused step and on rewind', async t => {
  const { dataset } = JSON.parse(readFileSync(new URL('../../tests/fixtures/k-means-2d.json', import.meta.url), 'utf8'))
  const page = await studio(t)
  const frames = new Map()
  page.on('websocket', socket => socket.on('framereceived', ({ payload }) => {
    if (Buffer.isBuffer(payload)) {
      const frame = decodeFrame(Uint8Array.from(payload).buffer)
      frames.set(frame.stepId, frame)
    }
  }))
  await page.locator('.studio-heading select').selectOption('k-means')
  const plot = page.getByRole('group', { name: 'K-Means data points and cluster centers' })
  await plot.waitFor()
  assert.equal(await plot.locator('.kmeans-point').count(), dataset.length)
  assert.equal(await plot.locator('.kmeans-center').count(), 0)
  await button(page, 'Run model').click()
  await finished(page)

  async function checkPlot(step) {
    await page.getByRole('heading', { name: step === 0 ? 'Initialization' : 'Iteration ' + step, exact: true }).waitFor()
    await page.locator('.kmeans-plot svg[aria-busy="false"]').waitFor()
    const frame = frames.get(step)
    assert.ok(frame, 'received Python frame for step ' + step)
    await assertKMeansPlot(plot, frame, dataset)
  }
  await checkPlot(2)
  await button(page, 'Restart from step 0').click()
  await checkPlot(0)
  await button(page, 'Step forward').click()
  await page.locator('.work-status').filter({ hasText: 'Paused · Step 1' }).waitFor()
  await checkPlot(1)
  await button(page, 'Step back').click()
  await checkPlot(0)
})

test('K-Means acceptance: repeat a seed and compare the final scene for one cluster and an empty cluster', async t => {
  const sample = JSON.parse(readFileSync(new URL('../../tests/fixtures/k-means-2d.json', import.meta.url), 'utf8'))
  const empty = JSON.parse(readFileSync(new URL('../../tests/fixtures/k-means-empty.json', import.meta.url), 'utf8'))
  const page = await studio(t)
  const runs = new Map()
  page.on('websocket', ws => ws.on('framereceived', ({ payload }) => {
    if (!Buffer.isBuffer(payload)) return
    const frame = decodeFrame(Uint8Array.from(payload).buffer)
    if (!runs.has(frame.sessionId)) runs.set(frame.sessionId, [])
    runs.get(frame.sessionId).push(frame)
  }))
  await page.locator('.studio-heading select').selectOption('k-means')
  const log = page.getByRole('region', { name: 'K-Means iteration log' })
  const plot = log.locator('svg[aria-busy="false"]')
  const table = log.getByRole('table', { name: 'Cluster centers and labels' })
  const fmt = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 7, useGrouping: false })
  const pair = (x, y) => `(${fmt.format(x)}, ${fmt.format(y)})`

  async function finalScene(dataset, expectedStep, expectedSSE) {
    await finished(page)
    await log.getByRole('heading', { name: 'Iteration ' + expectedStep, exact: true }).waitFor()
    const frames = [...runs.values()].at(-1)
    const frame = frames.at(-1)
    assert.equal(frame.stepId, expectedStep)
    await assertKMeansPlot(plot, frame, dataset)
    const tensor = id => frame.tensors.find(t => t.tensorId === id).values
    const centers = tensor(1), labels = tensor(2), sse = tensor(3)[0]
    assert.ok(Math.abs(sse - expectedSSE) < 1e-5)
    assert.equal(await log.locator('dd').innerText(), fmt.format(sse))
    const rows = Array.from({ length: centers.length / 2 }, (_, id) => [
      String(id), pair(centers[2*id], centers[2*id+1]),
      dataset.filter((_, i) => labels[i] === id).map(([x, y]) => pair(x, y)).join(' · ') || 'Empty cluster',
    ])
    assert.deepEqual(await table.locator('tbody tr').evaluateAll(elements =>
      elements.map(tr => [...tr.cells].map(cell => cell.textContent))), rows)
    const regions = await plot.evaluate(svg => {
      const cells = [...svg.querySelectorAll('.kmeans-cell')]
      const fills = [...svg.querySelectorAll('.kmeans-point')].map(dot => {
        const point = new DOMPoint(dot.cx.baseVal.value, dot.cy.baseVal.value)
        return cells.filter(cell => cell.isPointInFill(point)).map(cell => getComputedStyle(cell).fill)
      })
      const colors = [...svg.querySelectorAll('.kmeans-center')].map(c => getComputedStyle(c).stroke)
      const bounds = el => {
        const { x, y, width, height } = el.getBBox()
        return [x, y, width, height]
      }
      return { fills, colors, cells: cells.map(bounds), plane: bounds(svg.querySelector('.kmeans-brush > rect')) }
    })
    assert.equal(regions.cells.length, centers.length / 2)
    assert.deepEqual(regions.fills, [...labels].map(label => [regions.colors[label]]))
    if (regions.cells.length === 1) assert.deepEqual(regions.cells[0], regions.plane)
    return frames
  }

  await button(page, 'Run model').click()
  const first = await finalScene(sample.dataset, 2, 22)
  await button(page, 'Run model').click()
  const repeated = await finalScene(sample.dataset, 2, 22)
  assert.notEqual(first[0].sessionId, repeated[0].sessionId)
  const steps = frames => frames.map(({ stepId, tensors }) => [stepId, tensors])
  assert.deepEqual(steps(repeated), steps(first))

  await page.getByRole('slider', { name: 'Number of clusters (K)' }).press('Home')
  await finalScene(sample.dataset, 1, 172)
  await page.getByRole('combobox', { name: 'Mode / dataset' }).selectOption({ label: '6 points · Empty cluster C2' })
  assert.equal(await page.getByRole('slider', { name: 'Number of clusters (K)' }).inputValue(), '3')
  await button(page, 'Run model').click()
  await finalScene(empty.dataset, 2, 26/3)
  const lastRow = table.locator('tbody tr').nth(2)
  assert.deepEqual(await lastRow.locator('td').allTextContents(), ['(4, 2)', 'Empty cluster'])
  await page.getByRole('slider', { name: 'Training history' }).press('Home')
  await log.getByRole('heading', { name: 'Initialization', exact: true }).waitFor()
  assert.equal(await lastRow.locator('td').last().innerText(), '(4, 0) · (4, 4)')
})

test('K-Means moves its Voronoi bisector with the centers and restores step zero on rewind', async t => {
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('k-means')
  await button(page, 'Run model').click()
  await finished(page)
  const timeline = page.getByRole('slider', { name: 'Training history' })
  await timeline.press('Home')
  await page.getByRole('heading', { name: 'Initialization', exact: true }).waitFor()
  const plot = page.getByRole('group', { name: 'K-Means data points and cluster centers' })

  const drawing = () => plot.evaluate(svg => {
    const circles = selector => [...svg.querySelectorAll(selector)].map(c =>
      new DOMPoint(c.cx.baseVal.value, c.cy.baseVal.value))
    const [a, b] = circles('.kmeans-center')
    const points = circles('.kmeans-point')
    const cells = [...svg.querySelectorAll('.kmeans-cell')]
    const owners = p => cells.flatMap((cell, i) => cell.isPointInFill(p) ? [i] : [])
    // Probe both sides of the perpendicular bisector using the markers actually on screen.
    const dx = b.x - a.x, dy = b.y - a.y, length = Math.hypot(dx, dy)
    const probes = [-1, 1].map(sign => owners(new DOMPoint(
      (a.x + b.x) / 2 + sign * dx / length, (a.y + b.y) / 2 + sign * dy / length)))
    return {
      centers: [[a.x, a.y], [b.x, b.y]], paths: cells.map(cell => cell.getAttribute('d')),
      colors: [...svg.querySelectorAll('.kmeans-point')].map(c => getComputedStyle(c).fill),
      cellColors: cells.map(cell => getComputedStyle(cell).fill),
      owners: points.map(owners), probes, moving: svg.getAttribute('aria-busy') === 'true',
      // C1 starts at dataset point 2 and reaches point 3 at the end of round 1.
      progress: (b.x - points[2].x) / (points[3].x - points[2].x),
    }
  })
  function checkCells(scene) {
    assert.deepEqual(scene.probes, [[0], [1]])
    scene.owners.forEach((owners, i) => {
      assert.equal(owners.length, 1)
      assert.equal(scene.colors[i], scene.cellColors[owners[0]])
    })
  }
  const initial = await drawing()
  checkCells(initial)
  assert.equal(initial.progress, 0)
  await page.clock.install({ time: new Date('2030-01-01T00:00:00Z') })
  await page.clock.pauseAt(new Date('2030-01-01T00:00:02Z'))
  const forward = button(page, 'Step forward'), back = button(page, 'Step back')
  await forward.dispatchEvent('click')
  await page.getByRole('heading', { name: 'Iteration 1', exact: true }).waitFor()
  await page.clock.runFor(208)
  const mid = await drawing()
  assert.ok(mid.moving && mid.progress > 0.35 && mid.progress < 0.65)
  checkCells(mid)
  await back.dispatchEvent('click')
  await page.getByRole('heading', { name: 'Initialization', exact: true }).waitFor()
  assert.deepEqual((await drawing()).centers, mid.centers)
  await page.clock.runFor(96)
  const reversing = await drawing()
  assert.ok(reversing.moving && reversing.progress > 0 && reversing.progress < mid.progress)
  checkCells(reversing)
  await page.clock.runFor(480)
  assert.deepEqual(await drawing(), initial)
  await forward.dispatchEvent('click')
  await page.clock.runFor(640)
  const first = await drawing()
  assert.equal(first.progress, 1)
  checkCells(first)
  await forward.dispatchEvent('click')
  await page.clock.runFor(640)
  await timeline.press('Home')
  await page.getByRole('heading', { name: 'Initialization', exact: true }).waitFor()
  assert.deepEqual(await drawing(), initial)
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await forward.dispatchEvent('click')
  await page.getByRole('heading', { name: 'Iteration 1', exact: true }).waitFor()
  assert.deepEqual(await drawing(), first)
})

test('K-Means edits restart from the drawn dataset with the selected K and seed', async t => {
  const page = await studio(t)
  const starts = []
  page.on('websocket', ws => ws.on('framesent', ({ payload }) => {
    if (typeof payload !== 'string') return
    const message = JSON.parse(payload)
    if (message.type === 'START') starts.push(message)
  }))
  await page.locator('.studio-heading select').selectOption('k-means')
  const k = page.getByRole('slider', { name: 'Number of clusters (K)' })
  const seed = page.getByRole('spinbutton', { name: 'Initialization seed' })
  assert.equal(await k.inputValue(), '2')
  assert.equal(await seed.inputValue(), '35')
  await k.press('ArrowRight')
  await seed.fill('4294967295')
  await finished(page)
  assert.equal(starts.at(-1).params.k, 3)
  assert.equal(starts.at(-1).seed, 4294967295)
  assert.equal(await page.locator('.kmeans-center').count(), 3)
  await seed.fill('4294967296')
  assert.equal(await seed.evaluate(input => input.validity.valid), false)
  assert.match(await page.getByRole('alert').innerText(), /0 to 4,294,967,295/)
  assert.equal(await page.locator('.work-status').innerText(), 'Check input')
  assert.ok(await button(page, 'Run model').isDisabled())
  assert.ok(await button(page, 'Restart from step 0').isDisabled())
  await seed.press('Tab')
  assert.equal(await seed.inputValue(), '4294967295')
  assert.ok(await button(page, 'Run model').isEnabled())

  // Draw at the midpoint between dataset points (3, 0) and (9, 0) in client coordinates.
  const position = await page.locator('.kmeans-point').evaluateAll(points => {
    const a = points[2].getBoundingClientRect(), b = points[3].getBoundingClientRect()
    return { x: (a.x + a.width/2 + b.x + b.width/2)/2, y: a.y + a.height/2 }
  })
  await page.mouse.click(position.x, position.y)
  await page.locator('.dataset-size').filter({ hasText: '7 /' }).waitFor()
  await finished(page)
  const added = starts.at(-1).dataset.at(-1)
  assert.ok(Math.abs(added[0] - 6) < .06 && Math.abs(added[1]) < .06)
  const beforeDrag = starts.length
  await page.mouse.move(position.x, position.y)
  await page.mouse.down()
  await page.mouse.move(position.x + 60, position.y - 22, { steps: 5 })
  await page.mouse.up()
  await finished(page)
  assert.equal(starts.length, beforeDrag + 1)
  const edited = starts.at(-1)
  assert.ok(edited.dataset.length > 8)
  assert.equal(edited.dataset.length, await page.locator('.kmeans-point').count())
  assert.equal(Number(await k.getAttribute('max')), edited.dataset.length)
  await button(page, 'Restart from step 0').click()
  await page.getByRole('heading', { name: 'Initialization', exact: true }).waitFor()
  assert.deepEqual(starts.at(-1).dataset, edited.dataset)
  assert.equal(starts.at(-1).seed, edited.seed)
  const brush = button(page, 'Draw points')
  await brush.focus()
  await brush.press('ArrowRight')
  await brush.press('Enter')
  await finished(page)
  assert.equal(starts.at(-1).dataset.length, edited.dataset.length + 1)
})

test('K-Means links distances and update means to the selected round and pseudocode', async t => {
  const page = await studio(t)
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.locator('.studio-heading select').selectOption('k-means')
  await button(page, 'Run model').click()
  await finished(page)
  await page.getByRole('slider', { name: 'Training history' }).press('ArrowLeft')
  await page.getByRole('tab', { name: 'Math' }).click()
  const example = page.locator('.kmeans-example')
  assert.match(await example.innerText(), /C0.*d².*≈ 9.*d ≈ 3/)
  assert.equal(await page.locator('.kmeans-distance').count(), 1)
  await button(page, 'Update centers').click()
  assert.match(await example.innerText(), /4 outlined points.*C1 = \(36 \/ 4, 0 \/ 4\) ≈ \(9, 0\)/)
  assert.equal(await page.locator('.kmeans-update-group circle').count(), 4)
  await page.getByRole('tab', { name: 'Pseudocode' }).click()
  assert.match(await activeLine(page).innerText(), /Update centers/)
  await button(page, 'Assign clusters').click()
  assert.match(await activeLine(page).innerText(), /Assign clusters/)
  await page.getByRole('spinbutton', { name: 'Selected point' }).fill('6')
  assert.match(await example.innerText(), /Point 6.*C1.*≈ 13/)
  await page.getByRole('slider', { name: 'Training history' }).press('Home')
  assert.equal(await button(page, 'Update centers').isDisabled(), true)
})

test('a K-Means brush stroke stops at exactly 5,000 points', async t => {
  const page = await studio(t)
  const sample = JSON.parse(readFileSync(new URL('../../tests/fixtures/k-means-2d.json', import.meta.url), 'utf8'))
  const dataset = Array.from({ length: 4999 }, (_, i) => sample.dataset[i % sample.dataset.length])
  await page.route('**/tests/fixtures/k-means-2d.json*', route => route.fulfill({
    contentType: 'application/javascript', body: 'export default ' + JSON.stringify({ ...sample, dataset }),
  }))
  await page.locator('.studio-heading select').selectOption('k-means')
  const brush = button(page, 'Draw points')
  await page.locator('.dataset-size').filter({ hasText: '4,999 / 5,000' }).waitFor()
  await brush.scrollIntoViewIfNeeded()
  const box = await brush.boundingBox()
  await page.mouse.move(box.x + 55, box.y + 55)
  await page.mouse.down()
  await page.mouse.move(box.x + 95, box.y + 55, { steps: 3 })
  await page.mouse.up()
  await page.getByText('The dataset has reached the 5,000-point limit.').waitFor()
  assert.equal(await brush.isDisabled(), true)
  assert.match(await page.locator('.kmeans-plot figcaption').innerText(), /Drawing is off.*change K or the seed/)
  await finished(page)
  assert.equal(await page.locator('.kmeans-point').count(), 5000)
})

async function attentionBeamWidths(figure, keys) {
  // A canvas crossing the viewport edge by half a pixel can include a bright row of page background.
  await figure.evaluate(el => el.scrollIntoView({ block: 'center', behavior: 'instant' }))
  // Each tube arrives horizontally at its key. Sample its visible width just before the endpoint.
  const pixels = await canvasPixels(figure.getByRole('img'))
  const widths = await pixels.evaluate(({ data, width, height }, count) => Array.from({ length: count }, (_, k) => {
    let thickness = 0
    for (let y = Math.floor(k * height / count); y < Math.floor((k + 1) * height / count); y++) {
      if (data[4 * (y * width + width - 4) + 1] > 75) thickness++
    }
    return thickness
  }), keys)
  await pixels.dispose()
  return widths
}

async function canvasPixels(canvas) {
  const png = await canvas.screenshot({ scale: 'css' })
  return canvas.evaluateHandle(async (_, base64) => {
    const img = new Image()
    img.src = 'data:image/png;base64,' + base64
    await img.decode()
    const bitmap = document.createElement('canvas')
    bitmap.width = img.width
    bitmap.height = img.height
    const ctx = bitmap.getContext('2d')
    ctx.drawImage(img, 0, 0)
    return ctx.getImageData(0, 0, img.width, img.height)
  }, png.toString('base64'))
}

// Read the actual SVG area covering each marker, independently of the accuracy counter.
function regionsAtSamples(figure) {
  return figure.locator('svg.cart-region-plot').evaluate(svg => {
    const regions = [...svg.querySelectorAll('.cart-region')]
    return [...svg.querySelectorAll('.cart-training-point')].map(p => {
      const position = new DOMPoint(p.cx.baseVal.value, p.cy.baseVal.value)
      return regions.filter(r => r.isPointInFill(position)).map(r => ({
        leaf: Number(r.dataset.leaf), label: Number(r.dataset.label), fill: getComputedStyle(r).fill,
      }))
    })
  })
}

function setRange(locator, value) {
  return locator.evaluate((input, next) => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(input, String(next))
    input.dispatchEvent(new Event('input', { bubbles: true }))
  }, value)
}

test('CART displays the fitted split conditions, leaf labels and sample count for every node', async t => {
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('cart')
  await button(page, 'Run model').click()
  await finished(page)
  const graph = page.getByRole('group', { name: 'CART classification tree' })
  await graph.getByRole('button', { name: /Root node 0/ }).waitFor()
  const edges = graph.locator('.react-flow__edge')
  await edges.nth(3).waitFor({ state: 'attached' })
  assert.deepEqual((await edges.allTextContents()).sort(), ['False', 'False', 'True', 'True'].sort())
  for (const [label, samples] of [
    ['Root node 0 x₁ ≤ 0', 12], ['Leaf 1 Class 0', 6], ['Node 2 x₂ ≤ 1', 6],
    ['Leaf 3 Class 1', 4], ['Leaf 4 Class 2', 2],
  ]) {
    const node = graph.getByRole('button', { name: label, exact: true })
    await node.click()
    assert.equal(await node.getAttribute('aria-pressed'), 'true')
    assert.match(await page.locator('.cart-selection').innerText(), new RegExp(samples + ' / 12 samples'))
  }
  const root = graph.getByRole('button', { name: /Root node 0/ })
  await root.focus()
  await root.press('Enter')
  assert.match(await page.locator('.cart-selection').innerText(), /12 \/ 12 samples/)
  await button(page, 'Run model').click()
  await finished(page)
  await page.locator('.cart-selection').filter({ hasText: 'Select a node' }).waitFor()
})

test('CART partitions the feature plane by fitted leaf and updates both views when max depth changes', async t => {
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('cart')
  const depth = page.getByRole('slider', { name: 'Maximum depth' })
  assert.equal(await depth.inputValue(), '2')
  await button(page, 'Run model').click()
  await finished(page)
  const figure = page.getByRole('figure', { name: 'Decision regions' })
  const plottedLabels = async () => (await regionsAtSamples(figure)).map(regions => regions.map(r => r.label))
  const classes = [0,0,0,0,0,0,1,1,2,1,1,2]
  assert.deepEqual(await plottedLabels(), classes.map(c => [c]))
  assert.match(await figure.innerText(), /3 leaf regions · 12\/12 correct/)
  await depth.press('ArrowLeft')
  await figure.getByText('2 leaf regions · 10/12 correct').waitFor()
  assert.deepEqual(await plottedLabels(), classes.map(c => [Math.min(1, c)]))
  assert.equal(await page.locator('.cart-node-face').count(), 3)
  await button(figure, '3D').click()
  const canvas = figure.getByRole('img', { name: /CART cross section/ })
  await canvas.waitFor()
  await depth.press('ArrowRight')
  await figure.getByText('3 leaf regions · 12/12 correct').waitFor()
  assert.ok(await canvas.evaluate(el => !el.getContext('webgl2').isContextLost()))
  await button(figure, '2D').click()
  assert.equal(await page.locator('.cart-node-face').count(), 5)
  assert.deepEqual(await plottedLabels(), classes.map(c => [c]))
})

test('CART keeps the region, point path, Gini and pseudocode on the same fitted node', async t => {
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('cart')
  await button(page, 'Run model').click()
  await finished(page)
  const tab = name => page.getByRole('tab', { name }).click()
  const overlay = page.locator('.cart-focus-box')
  await tab('Math')
  await button(page, 'Show Gini impurity at the root').click()
  assert.match(await page.locator('.cart-gini').innerText(), /Gini decrease ≈ 0\.389/)
  await button(page, 'False → Node 2').click()
  assert.equal(await overlay.getAttribute('data-node'), '2')
  assert.match(await page.locator('.cart-gini').innerText(), /Gini decrease ≈ 0\.444/)
  assert.equal(await page.locator('.cart-focus-cut').count(), 1)
  await tab('Pseudocode')
  assert.match(await activeLine(page).innerText(), /x₂ ≤ 1/)
  await button(page, 'Point (3, 2), class 2').press('Enter')
  const route = page.getByRole('group', { name: 'Point path' })
  assert.deepEqual(await route.getByRole('button').allTextContents(), ['Root node 0', 'Node 2', 'Leaf 4'])
  assert.equal(await page.locator('.cart-path-edge').count(), 2)
  assert.equal(await overlay.getAttribute('data-node'), '4')
  assert.match(await activeLine(page).innerText(), /return.*class 2/)
  await button(route, 'Node 2').click()
  assert.match(await activeLine(page).innerText(), /go right/)
  await button(page, 'Point (3, 0), class 1').click()
  await button(route, 'Node 2').click()
  assert.match(await activeLine(page).innerText(), /go left/)
  await button(page, 'Point (3, 2), class 2').click()
  await page.getByRole('slider', { name: 'Maximum depth' }).press('ArrowLeft')
  await page.locator('.cart-route').getByText('True label 2 · Predicted class 1').waitFor()
  assert.deepEqual(await route.getByRole('button').allTextContents(), ['Root node 0', 'Leaf 2'])
  await tab('Math')
  assert.match(await page.locator('.cart-gini').innerText(), /Class 1 has 4 samples · Class 2 has 2 samples/)
  assert.equal(await page.locator('.cart-gini-children').count(), 0)
  await button(page, 'Run model').click()
  await button(page, 'Show Gini impurity at the root').waitFor()
  assert.equal(await route.count(), 0)
  assert.equal(await overlay.count(), 0)
})

test('a click on a visible 3D training point selects its route and rotating preserves the choice', async t => {
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('cart')
  await button(page, 'Run model').click()
  await finished(page)
  const figure = page.getByRole('figure', { name: 'Decision regions' })
  await button(figure, '3D').click()
  const canvas = figure.locator('canvas')
  // Locate a rendered purple training dot, independent of the camera transform and hit testing.
  const pixels = await canvasPixels(canvas)
  const pixel = await pixels.evaluate(({ data: rgba, width }) => {
    for (let i = 0; i < rgba.length; i += 4) {
      const [r, g, b] = rgba.subarray(i, i + 3)
      if (b > 90 && r < 100 && g < 85 && b > r * 1.6) {
        return { x: (i / 4) % width, y: Math.floor(i / 4 / width) }
      }
    }
    throw new Error('Missing class 2 marker in the 3D scene')
  })
  await pixels.dispose()
  await canvas.click({ position: pixel })
  const route = page.locator('.cart-route')
  await route.getByText('True label 2 · Predicted class 2').waitFor()
  const chosen = await route.innerText()
  const box = await canvas.boundingBox()
  await page.mouse.move(box.x + 70, box.y + 90)
  await page.mouse.down()
  await page.mouse.move(box.x + 115, box.y + 100, { steps: 6 })
  await page.mouse.up()
  assert.equal(await route.innerText(), chosen)
  const rotated = await canvas.screenshot()
  await button(page.getByRole('group', { name: 'Point path' }), 'Node 2').click()
  assert.ok(!rotated.equals(await canvas.screenshot()), 'a split node highlights its area in the rotated scene')
  await button(figure, '2D').click()
  assert.equal(await page.locator('.cart-focus-box').getAttribute('data-node'), '2')
  assert.equal(await page.locator('.cart-pick-point[aria-pressed=true]').count(), 1)
})

test('CART acceptance: each training point matches its tree leaf and colored region across the two presets', async t => {
  const examples = JSON.parse(readFileSync(new URL('../../tests/fixtures/cart-acceptance.json', import.meta.url), 'utf8'))
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('cart')
  const picker = page.getByRole('combobox', { name: 'Mode / dataset' })
  const figure = page.getByRole('figure', { name: 'Decision regions' })
  const graph = page.getByRole('group', { name: 'CART classification tree' })
  const route = page.getByRole('group', { name: 'Point path' })
  // Reference leaf IDs from scikit-learn apply(). Leaves 1 and 6 both predict class 0.
  const cases = [
    { name: '16 points · Multiple splits', data: examples.multiSplit.dataset,
      leaves: [1,1,1,1, 1,1,1,1, 3,3,5,5, 3,3,6,6] },
    { name: '6 points · One class', data: examples.singleClass.dataset, leaves: [0,0,0,0,0,0] },
  ]
  for (const { name, data, leaves } of cases) {
    await picker.selectOption({ label: name })
    await page.locator('.cart-empty').waitFor()
    assert.equal(await route.count(), 0)
    await button(page, 'Run model').click()
    await finished(page)
    const nLeaves = new Set(leaves).size
    await figure.getByText(`${nLeaves} ${nLeaves === 1 ? 'leaf region' : 'leaf regions'} · ${data.length}/${data.length} correct`).waitFor()
    assert.equal(await graph.locator('.cart-node-face').count(), 2 * nLeaves - 1)
    assert.equal(await figure.locator('.cart-split-line').count(), nLeaves - 1)
    const regions = await regionsAtSamples(figure)
    assert.equal(regions.length, data.length)
    const palette = new Map()
    for (const [i, [x, y, label]] of data.entries()) {
      const hits = regions[i]
      assert.equal(hits.length, 1)
      assert.equal(hits[0].leaf, leaves[i])
      assert.equal(hits[0].label, label)
      if (palette.has(label)) assert.equal(hits[0].fill, palette.get(label))
      palette.set(label, hits[0].fill)
      await button(figure, `Point (${x}, ${y}), class ${label}`).click()
      assert.equal(await route.getByRole('button').last().innerText(), 'Leaf ' + leaves[i])
      await graph.getByRole('button', { name: `Leaf ${leaves[i]} Class ${label}`, exact: true, pressed: true }).waitFor()
      assert.ok(await page.locator('.cart-route').getByText(`True label ${label} · Predicted class ${label}`).isVisible())
    }
    assert.equal(new Set(palette.values()).size, palette.size)
    await button(page, 'Clear selection').click()
    await button(figure, '3D').click()
    const pixels = await canvasPixels(figure.locator('canvas'))
    const floorColors = [...palette.values()].map(css => css.match(/\d+/g).map(Number))
    const areas = await pixels.evaluate(({ data }, colors) => colors.map(([r, g, b]) => {
      let count = 0
      for (let i = 0; i < data.length; i += 4) {
        if (Math.abs(data[i] - r) <= 2 && Math.abs(data[i+1] - g) <= 2 && Math.abs(data[i+2] - b) <= 2) count++
      }
      return count
    }), floorColors)
    await pixels.dispose()
    assert.ok(areas.every(count => count > 25), 'each 2D class color is visible on the 3D floor')
    await figure.getByRole('combobox').selectOption(String(data.length - 1))
    assert.equal(await route.getByRole('button').last().innerText(), 'Leaf ' + leaves.at(-1))
  }
  await page.getByRole('tab', { name: 'Math' }).click()
  assert.match(await page.locator('.cart-gini').innerText(), /Class 7 has 6 samples/)
  assert.equal(await page.locator('.cart-gini b').innerText(), '0')
  assert.equal(await route.getByRole('button').count(), 1)
})

test('switch from a computing RBF session to regression, then run both regression modes', async t => {
  const page = await studio(t)
  const commands = []
  page.on('websocket', socket => {
    if (new URL(socket.url()).pathname !== '/ws') return
    socket.on('framesent', ({ payload }) => commands.push(JSON.parse(payload)))
  })
  await page.locator('.studio-heading select').selectOption('svm')
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(await metric(page, 'Correct predictions'), '32/36')
  await page.locator('.mode-select select').selectOption('1')
  // Subscribe before opening the RBF socket so the switch can occur during a fast local fit.
  await page.evaluate(() => {
    const NativeSocket = window.WebSocket
    window.WebSocket = class extends NativeSocket {
      constructor(...args) {
        super(...args)
        if (args[1] === 'mlviz.v2') window.rbfSocket = this
        window.WebSocket = NativeSocket
      }
    }
  })
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(await metric(page, 'Correct predictions'), '36/36')
  await button(page, '3D').click()
  await page.getByRole('img', { name: /SVM decision surface/ }).waitFor()
  await page.getByRole('tab', { name: 'Pseudocode' }).click()
  await page.evaluate(() => {
    const oldSocket = window.rbfSocket
    oldSocket.addEventListener('message', function switchModel(event) {
      if (typeof event.data !== 'string') return
      const status = JSON.parse(event.data)
      if (status.type !== 'STATUS' || status.state !== 'computing' || status.revision !== 1) return
      oldSocket.removeEventListener('message', switchModel)
      window.switchObservation = {
        id: status.session_id,
        pending: document.querySelector('.computing-badge')?.textContent,
        line: document.querySelector('.code-lines [aria-current="step"]')?.textContent,
      }
      const catalog = document.querySelector('.studio-heading select')
      catalog.value = 'linear-regression'
      catalog.dispatchEvent(new Event('change', { bubbles: true }))
    })
  })
  await page.locator('[name=gamma]').press('ArrowRight')
  await page.locator('#timeline').waitFor()
  await page.waitForFunction(() => window.rbfSocket.readyState === WebSocket.CLOSED)
  const observed = await page.evaluate(() => window.switchObservation)
  assert.equal(observed.pending, 'Computing…')
  assert.match(observed.line, /Draw the boundary/)
  assert.ok(commands.some(cmd => cmd.type === 'CANCEL' && cmd.session_id === observed.id))
  assert.equal(await page.locator('.metrics dd').count(), 0)
  await page.getByRole('tab', { name: 'Pseudocode' }).click()
  assert.equal(await activeLine(page).count(), 0)
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(await metric(page, 'Slope w'), '2.00000')
  assert.equal(await metric(page, 'Intercept b'), '1.00000')
  assert.match(await activeLine(page).innerText(), /Step 40/)
  await page.locator('.mode-select select').selectOption('1')
  await page.locator('[name=threshold]').waitFor()
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Run model').click()
  await finished(page)
  assert.equal(await metric(page, 'Correct predictions'), '10/10')
})

test('Cache window keeps both edges playable and drops packets when switching to PCA and back', async t => {
  const page = await studio(t)
  await page.evaluate(observeResources, false)
  const cdp = await page.context().newCDPSession(page)
  const catalog = page.getByLabel('Algorithm catalog')
  const timeline = page.getByRole('slider', { name: 'Training history' })
  const latest = 120, first = latest - 63
  const at = step => page.locator('.playback-caption output')
    .getByText(`Step ${step} / ${latest}`, { exact: true }).waitFor()
  // Keep originals in the test process so the browser can release every packet.
  const packets = [], requests = []
  page.on('websocket', socket => {
    let regression = false
    socket.on('framesent', ({ payload }) => {
      const message = JSON.parse(payload)
      if (message.type === 'START') regression = message.algo_id === 'linear-regression'
      if (regression && message.type === 'GET_SNAPSHOT') requests.push(message.step_id)
    })
    socket.on('framereceived', ({ payload }) => {
      if (regression && Buffer.isBuffer(payload)) packets.push(payload)
    })
  })

  // Keep two complete switches in the general suite. The dedicated memory check takes several minutes.
  const cycles = process.env.npm_lifecycle_event === 'test:cache' ? 12 : 2
  for (let cycle = 1; cycle <= cycles; cycle++) {
    await page.getByLabel('Mode / dataset').selectOption({ label: 'Linear Regression · 1,200 points' })
    await page.getByLabel('Speed').selectOption('4')
    // Set both inputs in one debounce window. A slower fit keeps the two ends visually distinct.
    await page.locator('.controls').evaluate((form, steps) => {
      const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set
      for (const [name, value] of Object.entries({ learning_rate: 0.01, epochs: steps })) {
        const input = form.elements.namedItem(name)
        set.call(input, String(value))
        input.dispatchEvent(new Event('input', { bubbles: true }))
      }
    }, latest)
    await finished(page)
    await at(latest)
    assert.equal(packets.length, latest + 1)
    packets.forEach((packet, i) => assert.equal(packet.readUInt32LE(12), i))
    const latestMetrics = await page.locator('.metrics').innerText()
    const hint = await page.locator('#timeline-lock').innerText()
    assert.match(hint, /Steps 0–56 are locked.*Restart from step 0/)
    assert.equal(await timeline.getAttribute('aria-describedby'), 'timeline-lock')
    assert.equal(await page.locator('.timeline').getAttribute('title'), hint)
    const left = await page.locator('.timeline-track i').evaluate(el => parseFloat(el.style.left))
    assert.ok(Math.abs(left - 100 * (first - 0.5) / latest) < 0.001)

    await setRange(timeline, first)
    await at(first)
    const firstMetrics = await page.locator('.metrics').innerText()
    assert.notEqual(firstMetrics, latestMetrics)
    assert.ok(await button(page, 'Step back').isDisabled())
    await timeline.press('ArrowLeft')
    await timeline.press('Home')
    assert.equal(await timeline.inputValue(), String(first))
    assert.equal(await page.locator('.metrics').innerText(), firstMetrics)
    assert.deepEqual(requests, [first])
    await button(page, 'Step forward').click()
    await at(first + 1)
    await timeline.press('End')
    await at(latest)
    assert.ok(await button(page, 'Step forward').isDisabled())
    await button(page, 'Step back').click()
    await at(latest - 1)
    await button(page, 'Step forward').click()
    await at(latest)

    // Play from the end wraps to the first available step. The newest frame is already local.
    await button(page, 'Play').click()
    await button(page, 'Pause').waitFor()
    await button(page, 'Play').waitFor()
    await at(latest)
    assert.equal(await page.locator('.metrics').innerText(), latestMetrics)
    assert.deepEqual(requests, [first, first + 1, latest - 1, ...Array.from({ length: 63 }, (_, i) => first + i)])
    assert.equal(packets.length, latest + 1 + requests.length)
    requests.forEach((id, i) => assert.ok(packets[latest + 1 + i].equals(packets[id]), 'snapshot ' + id))
    packets.length = requests.length = 0

    await catalog.selectOption('pca')
    await button(page, 'Run model').click()
    await page.getByRole('img', { name: /3D point cloud/ }).waitFor()
    await catalog.selectOption('linear-regression')
    await page.locator('.work-status').getByText('Ready', { exact: true }).waitFor()
    assert.equal(await page.locator('.playback-caption output').innerText(), 'No steps yet')
    assert.equal(await page.locator('#timeline-lock').count(), 0)
    assert.equal(await page.locator('.metrics dd').count(), 0)
    await page.waitForFunction(() => {
      const { sockets, textures, contexts, keyListeners } = window.sessionAudit.counts()
      return sockets === 0 && textures === 0 && contexts === 0 && keyListeners === 0
    })
    assert.equal(await page.evaluate(() => window.sessionAudit.counts().cancelled), 2 * cycle)
    await cdp.send('HeapProfiler.collectGarbage')
    assert.deepEqual(await page.evaluate(() => window.sessionAudit.retained()), { frames: 0, contexts: 0 })
    const { usedSize, backingStorageSize } = await cdp.send('Runtime.getHeapUsage')
    t.diagnostic(`Cache cycle ${cycle} | JS heap ${(usedSize / 2**20).toFixed(2)} MiB | backing storage ${(backingStorageSize / 2**20).toFixed(2)} MiB`)
  }
})

test('seek a cached heavy step, reject an evicted step and reset without displaying the previous run', async t => {
  const page = await studio(t)
  const latest = 70, earliest = latest - 64 + 1
  const packets = [], snapshots = []
  page.on('websocket', socket => {
    if (new URL(socket.url()).pathname !== '/ws') return
    socket.on('framereceived', ({ payload }) => {
      if (Buffer.isBuffer(payload) && payload.readUInt32LE(12) === earliest) packets.push(payload)
    })
    socket.on('framesent', ({ payload }) => {
      const cmd = JSON.parse(payload)
      if (cmd.type === 'GET_SNAPSHOT') snapshots.push(cmd.step_id)
    })
  })
  await page.locator('.mode-select select').selectOption('2')
  await page.locator('.preset-name').filter({ hasText: '1,200' }).waitFor()
  await page.getByRole('tab', { name: 'Pseudocode' }).click()
  await page.locator('.playback select').selectOption('4')
  await setRange(page.locator('[name=epochs]'), latest)
  await finished(page)
  assert.match(await page.locator('#timeline-lock').innerText(), /locked/)
  const timeline = page.locator('#timeline')
  await setRange(timeline, earliest)
  await activeLine(page).filter({ hasText: 'Step ' + earliest }).waitFor()
  assert.equal(packets.length, 2)
  assert.ok(packets[0].equals(packets[1]))
  assert.ok(await button(page, 'Step back').isDisabled())
  const oldMetrics = await page.locator('.metrics').innerText()
  await timeline.press('ArrowLeft')
  assert.equal(await timeline.inputValue(), String(earliest))
  assert.equal(await page.locator('.metrics').innerText(), oldMetrics)
  assert.deepEqual(snapshots, [earliest])

  // Observe the render between the reset click and the first packet from the new socket.
  await page.evaluate(() => {
    const oldCanvas = document.querySelector('.scene-stage canvas')
    const observer = new MutationObserver(() => {
      if (document.querySelector('.playback-caption output').textContent !== 'No steps yet') return
      window.pendingReset = {
        line: document.querySelector('.code-lines [aria-current="step"]')?.textContent ?? null,
        metrics: document.querySelector('.metrics').textContent,
        freshCanvas: document.querySelector('.scene-stage canvas') !== oldCanvas,
        busy: document.querySelector('.scene-stage').getAttribute('aria-busy'),
      }
      observer.disconnect()
    })
    observer.observe(document.querySelector('.workbench'), { subtree: true, childList: true, characterData: true })
  })
  await button(page, 'Restart from step 0').click()
  await activeLine(page).filter({ hasText: 'Step 0' }).waitFor()
  assert.deepEqual(await page.evaluate(() => window.pendingReset), { line: null, metrics: '', freshCanvas: true, busy: 'true' })
  assert.equal(await timeline.getAttribute('max'), '0')
  assert.equal(await page.locator('#timeline-lock').count(), 0)
  const zeroMetrics = await page.locator('.metrics').innerText()
  await button(page, 'Step forward').click()
  await activeLine(page).filter({ hasText: 'Step 1' }).waitFor()
  await button(page, 'Step back').click()
  await activeLine(page).filter({ hasText: 'Step 0' }).waitFor()
  assert.equal(await page.locator('.metrics').innerText(), zeroMetrics)
})

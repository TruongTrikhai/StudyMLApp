import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import { chromium } from 'playwright'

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
const finished = page => page.locator('.work-status').filter({ hasText: 'Hoàn thành' }).waitFor()
const metric = (page, label) => page.locator('.metrics > div').filter({ has: page.getByText(label, { exact: true }) }).locator('dd').innerText()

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
  await button(page, 'Chạy mô hình').click()
  await finished(page)
  const graph = page.getByRole('group', { name: 'Cây phân loại CART' })
  await graph.getByRole('button', { name: /Nút gốc 0/ }).waitFor()
  const edges = graph.locator('.react-flow__edge')
  await edges.nth(3).waitFor({ state: 'attached' })
  assert.deepEqual((await edges.allTextContents()).sort(), ['Sai', 'Sai', 'Đúng', 'Đúng'].sort())
  for (const [label, samples] of [
    ['Nút gốc 0 x₁ ≤ 0', 12], ['Lá 1 Lớp 0', 6], ['Nút 2 x₂ ≤ 1', 6],
    ['Lá 3 Lớp 1', 4], ['Lá 4 Lớp 2', 2],
  ]) {
    const node = graph.getByRole('button', { name: label, exact: true })
    await node.click()
    assert.equal(await node.getAttribute('aria-pressed'), 'true')
    assert.match(await page.locator('.cart-selection').innerText(), new RegExp(samples + ' / 12 mẫu'))
  }
  const root = graph.getByRole('button', { name: /Nút gốc 0/ })
  await root.focus()
  await root.press('Enter')
  assert.match(await page.locator('.cart-selection').innerText(), /12 \/ 12 mẫu/)
  await button(page, 'Chạy mô hình').click()
  await finished(page)
  await page.locator('.cart-selection').filter({ hasText: 'Chọn một nút' }).waitFor()
})

test('CART partitions the feature plane by fitted leaf and updates both views when max depth changes', async t => {
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('cart')
  const depth = page.getByRole('slider', { name: 'Độ sâu tối đa' })
  assert.equal(await depth.inputValue(), '2')
  await button(page, 'Chạy mô hình').click()
  await finished(page)
  const figure = page.getByRole('figure', { name: 'Vùng quyết định' })
  const plottedLabels = async () => (await regionsAtSamples(figure)).map(regions => regions.map(r => r.label))
  const classes = [0,0,0,0,0,0,1,1,2,1,1,2]
  assert.deepEqual(await plottedLabels(), classes.map(c => [c]))
  assert.match(await figure.innerText(), /3 vùng lá · 12\/12 điểm đúng/)
  await depth.press('ArrowLeft')
  await figure.getByText('2 vùng lá · 10/12 điểm đúng').waitFor()
  assert.deepEqual(await plottedLabels(), classes.map(c => [Math.min(1, c)]))
  assert.equal(await page.locator('.cart-node-face').count(), 3)
  await button(figure, '3D').click()
  const canvas = figure.getByRole('img', { name: /Lát cắt CART/ })
  await canvas.waitFor()
  await depth.press('ArrowRight')
  await figure.getByText('3 vùng lá · 12/12 điểm đúng').waitFor()
  assert.ok(await canvas.evaluate(el => !el.getContext('webgl2').isContextLost()))
  await button(figure, '2D').click()
  assert.equal(await page.locator('.cart-node-face').count(), 5)
  assert.deepEqual(await plottedLabels(), classes.map(c => [c]))
})

test('CART keeps the region, point path, Gini and pseudocode on the same fitted node', async t => {
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('cart')
  await button(page, 'Chạy mô hình').click()
  await finished(page)
  const tab = name => page.getByRole('tab', { name }).click()
  const overlay = page.locator('.cart-focus-box')
  await tab('Toán học')
  await button(page, 'Xem Gini ở nút gốc').click()
  assert.match(await page.locator('.cart-gini').innerText(), /Mức giảm Gini ≈ 0,389/)
  await button(page, 'Sai → Nút 2').click()
  assert.equal(await overlay.getAttribute('data-node'), '2')
  assert.match(await page.locator('.cart-gini').innerText(), /Mức giảm Gini ≈ 0,444/)
  assert.equal(await page.locator('.cart-focus-cut').count(), 1)
  await tab('Giả mã')
  assert.match(await activeLine(page).innerText(), /x₂ ≤ 1/)
  await button(page, 'Điểm (3, 2), lớp 2').press('Enter')
  const route = page.getByRole('group', { name: 'Đường đi của điểm' })
  assert.deepEqual(await route.getByRole('button').allTextContents(), ['Nút gốc 0', 'Nút 2', 'Lá 4'])
  assert.equal(await page.locator('.cart-path-edge').count(), 2)
  assert.equal(await overlay.getAttribute('data-node'), '4')
  assert.match(await activeLine(page).innerText(), /trả về.*lớp 2/)
  await button(route, 'Nút 2').click()
  assert.match(await activeLine(page).innerText(), /đi sang phải/)
  await button(page, 'Điểm (3, 0), lớp 1').click()
  await button(route, 'Nút 2').click()
  assert.match(await activeLine(page).innerText(), /đi sang trái/)
  await button(page, 'Điểm (3, 2), lớp 2').click()
  await page.getByRole('slider', { name: 'Độ sâu tối đa' }).press('ArrowLeft')
  await page.locator('.cart-route').getByText('Nhãn thật 2 · Dự đoán lớp 1').waitFor()
  assert.deepEqual(await route.getByRole('button').allTextContents(), ['Nút gốc 0', 'Lá 2'])
  await tab('Toán học')
  assert.match(await page.locator('.cart-gini').innerText(), /Lớp 1 có 4 mẫu · Lớp 2 có 2 mẫu/)
  assert.equal(await page.locator('.cart-gini-children').count(), 0)
  await button(page, 'Chạy mô hình').click()
  await button(page, 'Xem Gini ở nút gốc').waitFor()
  assert.equal(await route.count(), 0)
  assert.equal(await overlay.count(), 0)
})

test('a click on a visible 3D training point selects its route and rotating preserves the choice', async t => {
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('cart')
  await button(page, 'Chạy mô hình').click()
  await finished(page)
  const figure = page.getByRole('figure', { name: 'Vùng quyết định' })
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
  await route.getByText('Nhãn thật 2 · Dự đoán lớp 2').waitFor()
  const chosen = await route.innerText()
  const box = await canvas.boundingBox()
  await page.mouse.move(box.x + 70, box.y + 90)
  await page.mouse.down()
  await page.mouse.move(box.x + 115, box.y + 100, { steps: 6 })
  await page.mouse.up()
  assert.equal(await route.innerText(), chosen)
  const rotated = await canvas.screenshot()
  await button(page.getByRole('group', { name: 'Đường đi của điểm' }), 'Nút 2').click()
  assert.ok(!rotated.equals(await canvas.screenshot()), 'a split node highlights its area in the rotated scene')
  await button(figure, '2D').click()
  assert.equal(await page.locator('.cart-focus-box').getAttribute('data-node'), '2')
  assert.equal(await page.locator('.cart-pick-point[aria-pressed=true]').count(), 1)
})

test('CART acceptance: each training point matches its tree leaf and colored region across the two presets', async t => {
  const examples = JSON.parse(readFileSync(new URL('../../tests/fixtures/cart-acceptance.json', import.meta.url), 'utf8'))
  const page = await studio(t)
  await page.locator('.studio-heading select').selectOption('cart')
  const picker = page.getByRole('combobox', { name: 'Chế độ / bộ dữ liệu' })
  const figure = page.getByRole('figure', { name: 'Vùng quyết định' })
  const graph = page.getByRole('group', { name: 'Cây phân loại CART' })
  const route = page.getByRole('group', { name: 'Đường đi của điểm' })
  // Reference leaf IDs from scikit-learn apply(). Leaves 1 and 6 both predict class 0.
  const cases = [
    { name: '16 điểm · Nhiều lần chia', data: examples.multiSplit.dataset,
      leaves: [1,1,1,1, 1,1,1,1, 3,3,5,5, 3,3,6,6] },
    { name: '6 điểm · Một lớp', data: examples.singleClass.dataset, leaves: [0,0,0,0,0,0] },
  ]
  for (const { name, data, leaves } of cases) {
    await picker.selectOption({ label: name })
    await page.locator('.cart-empty').waitFor()
    assert.equal(await route.count(), 0)
    await button(page, 'Chạy mô hình').click()
    await finished(page)
    const nLeaves = new Set(leaves).size
    await figure.getByText(`${nLeaves} vùng lá · ${data.length}/${data.length} điểm đúng`).waitFor()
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
      await button(figure, `Điểm (${x}, ${y}), lớp ${label}`).click()
      assert.equal(await route.getByRole('button').last().innerText(), 'Lá ' + leaves[i])
      await graph.getByRole('button', { name: `Lá ${leaves[i]} Lớp ${label}`, exact: true, pressed: true }).waitFor()
      assert.ok(await page.locator('.cart-route').getByText(`Nhãn thật ${label} · Dự đoán lớp ${label}`).isVisible())
    }
    assert.equal(new Set(palette.values()).size, palette.size)
    await button(page, 'Bỏ chọn').click()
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
    assert.equal(await route.getByRole('button').last().innerText(), 'Lá ' + leaves.at(-1))
  }
  await page.getByRole('tab', { name: 'Toán học' }).click()
  assert.match(await page.locator('.cart-gini').innerText(), /Lớp 7 có 6 mẫu/)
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
  await button(page, 'Chạy mô hình').click()
  await finished(page)
  assert.equal(await metric(page, 'Phân lớp đúng'), '32/36')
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
  await button(page, 'Chạy mô hình').click()
  await finished(page)
  assert.equal(await metric(page, 'Phân lớp đúng'), '36/36')
  await button(page, '3D').click()
  await page.getByRole('img', { name: /Mặt điểm quyết định SVM/ }).waitFor()
  await page.getByRole('tab', { name: 'Giả mã' }).click()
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
  assert.equal(observed.pending, 'Đang tính…')
  assert.match(observed.line, /Vẽ biên/)
  assert.ok(commands.some(cmd => cmd.type === 'CANCEL' && cmd.session_id === observed.id))
  assert.equal(await page.locator('.metrics dd').count(), 0)
  await page.getByRole('tab', { name: 'Giả mã' }).click()
  assert.equal(await activeLine(page).count(), 0)
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Chạy mô hình').click()
  await finished(page)
  assert.equal(await metric(page, 'Độ dốc w'), '2.00000')
  assert.equal(await metric(page, 'Hệ số chặn b'), '1.00000')
  assert.match(await activeLine(page).innerText(), /Bước 40/)
  await page.locator('.mode-select select').selectOption('1')
  await page.locator('[name=threshold]').waitFor()
  await page.locator('.playback select').selectOption('4')
  await button(page, 'Chạy mô hình').click()
  await finished(page)
  assert.equal(await metric(page, 'Phân lớp đúng'), '10/10')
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
  await page.locator('.preset-name').filter({ hasText: '1.200' }).waitFor()
  await page.getByRole('tab', { name: 'Giả mã' }).click()
  await page.locator('.playback select').selectOption('4')
  await setRange(page.locator('[name=epochs]'), latest)
  await finished(page)
  assert.match(await page.locator('#timeline-lock').innerText(), /đã khóa/)
  const timeline = page.locator('#timeline')
  await setRange(timeline, earliest)
  await activeLine(page).filter({ hasText: 'Bước ' + earliest }).waitFor()
  assert.equal(packets.length, 2)
  assert.ok(packets[0].equals(packets[1]))
  assert.ok(await button(page, 'Lùi 1 bước').isDisabled())
  const oldMetrics = await page.locator('.metrics').innerText()
  await timeline.press('ArrowLeft')
  assert.equal(await timeline.inputValue(), String(earliest))
  assert.equal(await page.locator('.metrics').innerText(), oldMetrics)
  assert.deepEqual(snapshots, [earliest])

  // Observe the render between the reset click and the first packet from the new socket.
  await page.evaluate(() => {
    const oldCanvas = document.querySelector('.scene-stage canvas')
    const observer = new MutationObserver(() => {
      if (document.querySelector('.playback-caption output').textContent !== 'Chưa có bước') return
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
  await button(page, 'Chạy lại từ bước 0').click()
  await activeLine(page).filter({ hasText: 'Bước 0' }).waitFor()
  assert.deepEqual(await page.evaluate(() => window.pendingReset), { line: null, metrics: '', freshCanvas: true, busy: 'true' })
  assert.equal(await timeline.getAttribute('max'), '0')
  assert.equal(await page.locator('#timeline-lock').count(), 0)
  const zeroMetrics = await page.locator('.metrics').innerText()
  await button(page, 'Tiến 1 bước').click()
  await activeLine(page).filter({ hasText: 'Bước 1' }).waitFor()
  await button(page, 'Lùi 1 bước').click()
  await activeLine(page).filter({ hasText: 'Bước 0' }).waitFor()
  assert.equal(await page.locator('.metrics').innerText(), zeroMetrics)
})

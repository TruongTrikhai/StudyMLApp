import assert from 'node:assert/strict'

export function observeResources(injectLateFrames = true) {
  let sockets = 0, cancelled = 0, lateFrames = 0, lastPacket
  let frameRefs = [], contextRefs = []
  let switchOnUpdate = false
  const keyHandlers = { keydown: new WeakSet(), keyup: new WeakSet() }
  let keyListeners = 0
  const listen = document.addEventListener, unlisten = document.removeEventListener
  document.addEventListener = function (type, fn, opts) {
    const handlers = keyHandlers[type]
    if (handlers instanceof WeakSet && opts?.capture && opts.passive && !handlers.has(fn)) {
      handlers.add(fn)
      keyListeners++
    }
    return listen.call(this, type, fn, opts)
  }
  document.removeEventListener = function (type, fn, opts) {
    if ((opts === true || opts?.capture) && keyHandlers[type] instanceof WeakSet && keyHandlers[type].delete(fn)) keyListeners--
    return unlisten.call(this, type, fn, opts)
  }
  const NativeSocket = window.WebSocket
  window.WebSocket = class extends NativeSocket {
    constructor(url, protocols) {
      super(url, protocols)
      if (protocols !== 'mlviz.v2') return
      sockets++
      this.addEventListener('close', () => sockets--, { once: true })
      let delayed = lastPacket
      this.addEventListener('message', event => {
        if (!event.isTrusted) return
        if (event.data instanceof ArrayBuffer) {
          // The new run has received "computing" and is about to receive its first real frame.
          if (delayed) {
            if (new DataView(delayed).getUint32(8, true) === new DataView(event.data).getUint32(8, true)) {
              throw new Error('Expected a delayed frame from a different session.')
            }
            lateFrames++
            this.dispatchEvent(new MessageEvent('message', { data: delayed }))
            delayed = null
          }
          frameRefs.push(new WeakRef(event.data))
          // Keep a separate copy for the next switch so the audit does not pin the app's buffer.
          if (injectLateFrames) lastPacket = event.data.slice(0)
        } else {
          const status = JSON.parse(event.data)
          if (switchOnUpdate && status.state === 'computing' && status.revision === 1) {
            switchOnUpdate = false
            const catalog = document.querySelector('.studio-heading select')
            catalog.value = 'lenet-5'
            catalog.dispatchEvent(new Event('change', { bubbles: true }))
          }
        }
      })
    }
    send(payload) {
      if (typeof payload === 'string' && JSON.parse(payload).type === 'CANCEL') cancelled++
      super.send(payload)
    }
  }

  let created = 0, textures = 0, contexts = 0
  const counts = new WeakMap()
  const handles = new WeakSet()
  const gl = WebGL2RenderingContext.prototype
  const create = gl.createTexture, remove = gl.deleteTexture
  gl.createTexture = function () {
    const handle = create.call(this)
    if (!handle) return handle
    if (!counts.has(this)) {
      contexts++
      contextRefs.push(new WeakRef(this))
      counts.set(this, 0)
      this.canvas.addEventListener('webglcontextlost', () => {
        textures -= counts.get(this)
        counts.delete(this)
        contexts--
      }, { once: true })
    }
    counts.set(this, counts.get(this) + 1)
    handles.add(handle)
    textures++
    created++
    return handle
  }
  gl.deleteTexture = function (handle) {
    remove.call(this, handle)
    if (counts.has(this) && handles.delete(handle)) {
      counts.set(this, counts.get(this) - 1)
      textures--
    }
  }
  window.sessionAudit = {
    switchDuringFit() { switchOnUpdate = true },
    counts() { return { sockets, cancelled, lateFrames, created, textures, contexts, keyListeners } },
    retained() {
      frameRefs = frameRefs.filter(ref => ref.deref() !== undefined)
      contextRefs = contextRefs.filter(ref => ref.deref() !== undefined)
      return { frames: frameRefs.length, contexts: contextRefs.length }
    },
  }
}

export async function checkSessionResources(t, page, cycles = 12) {
  await page.evaluate(observeResources)
  const cdp = await page.context().newCDPSession(page)
  const catalog = page.getByLabel('Algorithm catalog')
  const mode = page.getByLabel('Mode / dataset')
  const button = name => page.locator('.plugin-page').getByRole('button', { name, exact: true })
  const status = page.locator('.work-status')
  const counts = () => page.evaluate(() => window.sessionAudit.counts())
  const ready = () => status.getByText('Ready', { exact: true }).waitFor()
  async function switchAfterFirstFrame(preset, img, next) {
    await mode.selectOption({ label: preset })
    await ready()
    assert.equal(await page.locator('.playback-caption output').innerText(), 'No steps yet')
    await page.getByLabel('Speed').selectOption('0.25')
    await button('Run model').click()
    await page.getByRole('img', { name: img }).waitFor()
    await status.getByText('Receiving steps · Step 0', { exact: true }).waitFor()
    await catalog.selectOption(next)
  }

  await catalog.selectOption('svm')
  for (let cycle = 0; cycle < cycles; cycle++) {
    const before = await counts()
    await mode.selectOption({ label: 'RBF SVM · two moons' })
    await ready()
    assert.equal(await page.locator('.metrics dd').count(), 0)
    await button('3D').click()
    await page.getByRole('img', { name: /SVM decision surface/ }).waitFor()
    await button('Run model').click()
    await status.filter({ hasText: 'Complete' }).waitFor()
    assert.equal(await page.locator('.metrics').getByText('36/36', { exact: true }).count(), 1)
    await page.evaluate(() => window.sessionAudit.switchDuringFit())
    await page.keyboard.down('Control')
    assert.equal((await counts()).keyListeners, 2, 'orbit controls are listening for keydown and keyup')
    await page.getByRole('slider', { name: 'Gamma (γ)' }).press('ArrowRight')
    await page.getByRole('heading', { name: 'LeNet-5', exact: true }).waitFor()
    await page.keyboard.up('Control')

    await switchAfterFirstFrame('Digit sequence · 7 → 0', /conv1 activation heatmap/, 'vanilla-transformer')
    await switchAfterFirstFrame('Replay decoder prefixes · red fox runs', '3D attention beams for the selected query', 'svm')
    await ready()
    await page.waitForFunction(() => {
      const { sockets, textures, contexts } = window.sessionAudit.counts()
      return sockets === 0 && textures === 0 && contexts === 0
    })
    assert.equal(await page.getByRole('alert').count(), 0)
    assert.equal(await page.locator('.metrics dd').count(), 0)
    const after = await counts()
    assert.equal(after.keyListeners, 0, 'a closed 3D view still owns document keyboard listeners')
    assert.equal(after.cancelled - before.cancelled, 3)
    assert.equal(after.lateFrames - before.lateFrames, cycle === 0 ? 2 : 3)
    assert.ok(after.created > before.created)
    await cdp.send('HeapProfiler.collectGarbage')
    assert.deepEqual(await page.evaluate(() => window.sessionAudit.retained()), { frames: 0, contexts: 0 })
    const { usedSize, backingStorageSize } = await cdp.send('Runtime.getHeapUsage')
    t.diagnostic(`Cycle ${cycle} | JS heap ${(usedSize / 2**20).toFixed(2)} MiB | backing storage ${(backingStorageSize / 2**20).toFixed(2)} MiB | textures created ${after.created - before.created}, live ${after.textures} | active sockets ${after.sockets}`)
  }
}

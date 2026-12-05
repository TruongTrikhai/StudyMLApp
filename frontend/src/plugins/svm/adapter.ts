import type { SceneAdapter } from '../../registry'
import { metrics, plotBounds, readField } from './field'
import type { Field } from './field'
import { contourTarget, targetColors } from '../../core/lesson/targets'
import type { SceneTarget } from '../../core/lesson/targets'

const mount: SceneAdapter = (canvas, preset) => {
  const context = canvas.getContext('2d')
  if (!context) throw new Error('Could not open the 2D canvas.')
  const ctx = context
  const background = document.createElement('canvas')
  const points = preset.dataset
  const initialBounds = plotBounds(points)
  let field: Field | null = null
  let target: SceneTarget | null = null
  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = window.devicePixelRatio || 1
    if (!w || !h) return
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr)
      canvas.height = Math.round(h * dpr)
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, w, h)
    const [xmin, xmax, ymin, ymax] = field?.bounds ?? initialBounds
    const left = 32, right = w - 18, top = 15, bottom = h - 28
    const px = (x: number) => left + (x - xmin) / (xmax - xmin) * (right - left)
    const py = (y: number) => bottom - (y - ymin) / (ymax - ymin) * (bottom - top)
    if (field) ctx.drawImage(background, 0.5, 0.5, field.cols - 1, field.rows - 1, left, top, right - left, bottom - top)
    ctx.fillStyle = '#43574f'
    ctx.font = '12px "Segoe UI", sans-serif'
    ctx.textAlign = 'center'
    for (let x = Math.ceil(xmin); x <= xmax; x += Math.max(1, Math.ceil((xmax - xmin) / 7))) {
      ctx.fillText(String(x), px(x), bottom + 16)
    }
    ctx.fillText('x₁', right + 6, bottom + 23)
    ctx.textAlign = 'right'
    for (let y = Math.ceil(ymin); y <= ymax; y += Math.max(1, Math.ceil((ymax - ymin) / 5))) {
      ctx.fillText(String(y), left - 6, py(y) + 3)
    }
    ctx.fillText('x₂', left - 6, top)
    for (const { level, paths } of field?.contours ?? []) {
      const key = contourTarget(level)
      ctx.strokeStyle = targetColors[key]
      ctx.lineWidth = target === key ? 5 : level === 0 ? 2.7 : 1.6
      ctx.globalAlpha = target && target !== key ? 0.35 : 1
      ctx.setLineDash(level === 0 ? [] : [5, 4])
      ctx.beginPath()
      for (const path of paths) {
        ctx.moveTo(px(path[0][0]), py(path[0][1]))
        for (const [x, y] of path.slice(1)) ctx.lineTo(px(x), py(y))
      }
      ctx.stroke()
    }
    ctx.setLineDash([])
    ctx.globalAlpha = 1
    points.forEach(([x, y, label], i) => {
      const cx = px(x), cy = py(y)
      if (field?.support[i]) {
        ctx.beginPath()
        ctx.arc(cx, cy, 7.5, 0, 2 * Math.PI)
        ctx.lineWidth = 1.6
        ctx.strokeStyle = '#283b40'
        ctx.stroke()
      }
      ctx.beginPath()
      if (label === 0) ctx.arc(cx, cy, 4, 0, 2 * Math.PI)
      else {
        ctx.moveTo(cx, cy - 5)
        ctx.lineTo(cx + 4.5, cy + 4)
        ctx.lineTo(cx - 4.5, cy + 4)
        ctx.closePath()
      }
      ctx.fillStyle = label === 0 ? '#22648c' : '#a34814'
      ctx.fill()
    })
  }
  canvas.setAttribute('aria-label', 'SVM decision boundary, margins, and support vectors in the data plane')
  const observer = new ResizeObserver(draw)
  observer.observe(canvas)
  draw()
  return {
    apply(frame) {
      field = readField(frame, points.length)
      background.width = field.cols
      background.height = field.rows
      const image = new ImageData(field.cols, field.rows)
      for (let i = 0; i < field.scores.length; i++) {
        const row = Math.floor(i / field.cols), col = i % field.cols
        const offset = ((field.rows - 1 - row) * field.cols + col) * 4
        image.data.set(field.scores[i] < 0 ? [213, 232, 243, 255] : [249, 229, 210, 255], offset)
      }
      background.getContext('2d')!.putImageData(image, 0, 0)
      draw()
      return metrics(field, preset)
    },
    highlight(next) { target = next; draw() },
    get visibleTargets() {
      return (field?.contours ?? []).filter(entry => entry.paths.length > 0).map(entry => contourTarget(entry.level))
    },
    dispose() { observer.disconnect() },
  }
}
export default mount

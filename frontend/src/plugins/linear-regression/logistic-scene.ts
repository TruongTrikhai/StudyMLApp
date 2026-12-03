import type { SceneAdapter } from '../../registry'
import { targetColors } from '../../core/lesson/targets'
import type { SceneTarget } from '../../core/lesson/targets'

export const mountLogistic: SceneAdapter = (canvas, preset) => {
  const context = canvas.getContext('2d')
  if (!context) throw new Error('Trình duyệt không mở được canvas 2D.')
  const ctx = context
  const points = preset.dataset
  const xs = points.map(p => p[0]), ys = points.map(p => p[1])
  const xmin = Math.min(...xs) - 1, xmax = Math.max(...xs) + 1
  const ymin = Math.min(...ys) - 1, ymax = Math.max(...ys) + 1
  let model: { w1: number; w2: number; b: number; threshold: number; probabilities: Float32Array } | undefined
  let target: SceneTarget | null = null

  function draw() {
    const width = canvas.clientWidth, height = canvas.clientHeight
    if (!width || !height) return
    const dpr = window.devicePixelRatio || 1
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr)
      canvas.height = Math.round(height * dpr)
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, width, height)
    const left = 32, top = 14, right = width - 18, bottom = height - 32
    const px = (x: number) => left + (x - xmin) / (xmax - xmin) * (right - left)
    const py = (y: number) => bottom - (y - ymin) / (ymax - ymin) * (bottom - top)
    function line(x1: number, y1: number, x2: number, y2: number) {
      ctx.beginPath()
      ctx.moveTo(px(x1), py(y1))
      ctx.lineTo(px(x2), py(y2))
      ctx.stroke()
    }
    ctx.save()
    ctx.beginPath()
    ctx.rect(left, top, right - left, bottom - top)
    ctx.clip()
    if (model) {
      const { w1, w2, b } = model
      const cell = 8
      for (let j = top; j < bottom; j += cell) {
        const y = ymin + (bottom - j - cell / 2) / (bottom - top) * (ymax - ymin)
        for (let i = left; i < right; i += cell) {
          const x = xmin + (i - left + cell / 2) / (right - left) * (xmax - xmin)
          const p = 1 / (1 + Math.exp(-(w1 * x + w2 * y + b)))
          ctx.fillStyle = `rgb(${Math.round(194 + 48 * p)}, ${Math.round(226 - 13 * p)}, ${Math.round(244 - 58 * p)})`
          ctx.fillRect(i, j, cell, cell)
        }
      }
    }
    ctx.strokeStyle = '#8a9e99'
    ctx.lineWidth = 1
    line(xmin, 0, xmax, 0)
    line(0, ymin, 0, ymax)
    if (model && (model.w1 !== 0 || model.w2 !== 0)) {
      const { w1, w2, b, threshold } = model
      const offset = Math.log(threshold / (1 - threshold)) - b
      ctx.strokeStyle = target === 'threshold' ? targetColors.threshold : '#81491c'
      ctx.lineWidth = target === 'threshold' ? 5 : 2.5
      ctx.setLineDash(target === 'threshold' ? [] : [6, 4])
      if (Math.abs(w2) > Math.abs(w1)) line(xmin, (offset - w1 * xmin) / w2, xmax, (offset - w1 * xmax) / w2)
      else line((offset - w2 * ymin) / w1, ymin, (offset - w2 * ymax) / w1, ymax)
      ctx.setLineDash([])
    }
    ctx.restore()
    ctx.font = '12px "Segoe UI", sans-serif'
    ctx.fillStyle = '#334c48'
    ctx.textAlign = 'center'
    for (let x = Math.ceil(xmin); x <= xmax; x += Math.max(1, Math.ceil((xmax - xmin) / 6))) {
      ctx.fillText(String(x), px(x), bottom + 16)
    }
    ctx.fillText('x₁', right + 9, bottom + 28)
    ctx.textAlign = 'right'
    for (let y = Math.ceil(ymin); y <= ymax; y += Math.max(1, Math.ceil((ymax - ymin) / 6))) {
      ctx.fillText(String(y), left - 7, py(y) + 4)
    }
    ctx.fillText('x₂', left - 7, top - 3)
    ctx.textAlign = 'left'
    points.forEach(([x, y, label], i) => {
      const cx = px(x), cy = py(y)
      ctx.beginPath()
      if (label === 0) ctx.arc(cx, cy, 5, 0, 2 * Math.PI)
      else {
        ctx.moveTo(cx, cy - 6)
        ctx.lineTo(cx + 6, cy + 5)
        ctx.lineTo(cx - 6, cy + 5)
        ctx.closePath()
      }
      ctx.fillStyle = label === 0 ? '#22648c' : '#a34814'
      ctx.fill()
      if (model) {
        ctx.fillStyle = '#17322c'
        ctx.fillText(Math.round(model.probabilities[i] * 100) + '%', cx + 8, cy - 6)
      }
    })
    if (model && target === 'weights') {
      const norm = Math.hypot(model.w1, model.w2)
      const x = (xmin + xmax) / 2, y = (ymin + ymax) / 2
      const length = 0.26 * Math.min(xmax - xmin, ymax - ymin)
      const tipX = px(x + length * model.w1 / (norm || 1)), tipY = py(y + length * model.w2 / (norm || 1))
      ctx.strokeStyle = ctx.fillStyle = targetColors.weights
      ctx.lineWidth = 3
      if (norm) {
        const angle = Math.atan2(tipY - py(y), tipX - px(x))
        ctx.beginPath()
        ctx.moveTo(px(x), py(y))
        ctx.lineTo(tipX, tipY)
        for (const offset of [-0.5, 0.5]) {
          ctx.moveTo(tipX, tipY)
          ctx.lineTo(tipX - 10 * Math.cos(angle + offset), tipY - 10 * Math.sin(angle + offset))
        }
        ctx.stroke()
      }
      ctx.fillText(norm ? 'w' : 'w = 0', tipX + 5, tipY - 4)
    }
  }

  canvas.setAttribute('aria-label', 'Dữ liệu hai lớp, xác suất thuộc lớp 1 và đường biên quyết định')
  const observer = new ResizeObserver(draw)
  observer.observe(canvas)
  draw()
  return {
    apply(frame) {
      const p = frame.tensors.find(t => t.tensorId === 1)?.values
      const metrics = frame.tensors.find(t => t.tensorId === 2)?.values
      if (!(p instanceof Float32Array) || p.length !== points.length ||
          !(metrics instanceof Float32Array) || metrics.length !== 5) {
        throw new Error('Gói dữ liệu Logistic Regression không hợp lệ.')
      }
      const [w1, w2, b, loss, threshold] = metrics
      model = { w1, w2, b, threshold, probabilities: p }
      draw()
      const correct = points.filter((point, i) => Number(p[i] >= threshold) === point[2]).length
      return [
        { label: 'Log loss', value: loss.toFixed(4) },
        { label: 'Phân lớp đúng', value: `${correct}/${points.length}` },
        { label: 'Ngưỡng đã áp dụng', value: threshold.toFixed(2) },
      ]
    },
    highlight(next) { target = next; draw() },
    get visibleTargets(): SceneTarget[] {
      if (!model) return []
      const { w1, w2, b, threshold } = model
      const level = Math.log(threshold / (1 - threshold))
      const corners = [xmin, xmax].flatMap(x => [ymin, ymax].map(y => w1 * x + w2 * y + b))
      return (w1 || w2) && Math.min(...corners) <= level && level <= Math.max(...corners)
        ? ['weights', 'threshold'] : ['weights']
    },
    dispose() { observer.disconnect() },
  }
}

import type { SceneAdapter } from '../../registry'
import { mountLogistic } from './logistic-scene'

const mount: SceneAdapter = (canvas, preset) => {
  if (preset.params?.mode === 'logistic') return mountLogistic(canvas, preset)
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('Trình duyệt không mở được canvas 2D.')
  const points = preset.dataset
  const order = points.map((_, i) => i).sort((a, b) => points[a][0] - points[b][0])
  const xs = points.map(([x]) => x)
  const ys = points.map(([, y]) => y)
  const average = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length
  const xMean = average(xs), yMean = average(ys)
  const variance = average(xs.map(x => (x - xMean) ** 2))
  const slope = variance ? average(xs.map((x, i) => (x - xMean) * (ys[i] - yMean))) / variance : 0
  const intercept = yMean - slope * xMean
  let predictions: Float32Array | undefined

  function draw() {
    if (!ctx) return
    const width = canvas.clientWidth, height = canvas.clientHeight
    if (!width || !height) return
    const dpr = window.devicePixelRatio || 1
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr)
      canvas.height = Math.round(height * dpr)
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, width, height)
    const xmin = Math.floor(Math.min(...xs)) - 1, xmax = Math.ceil(Math.max(...xs)) + 1
    const ymin = Math.floor(Math.min(0, ...ys)) - 1, ymax = Math.ceil(Math.max(0, ...ys)) + 1
    const px = (x: number) => 36 + (x - xmin) / (xmax - xmin) * (width - 56)
    const py = (y: number) => height - 27 - (y - ymin) / (ymax - ymin) * (height - 48)
    function line(x1: number, y1: number, x2: number, y2: number) {
      ctx!.beginPath()
      ctx!.moveTo(px(x1), py(y1))
      ctx!.lineTo(px(x2), py(y2))
      ctx!.stroke()
    }
    ctx.font = '12px "Segoe UI", sans-serif'
    ctx.fillStyle = '#455e57'
    ctx.lineWidth = 1
    const xStep = Math.max(1, Math.ceil((xmax - xmin) / 8))
    const yStep = Math.max(1, Math.ceil((ymax - ymin) / 7))
    for (let x = Math.ceil(xmin / xStep) * xStep; x <= xmax; x += xStep) {
      ctx.strokeStyle = x === 0 ? '#81988e' : '#dde8df'
      line(x, ymin, x, ymax)
      ctx.textAlign = 'center'
      ctx.fillText(String(x), px(x), height - 9)
    }
    for (let y = Math.ceil(ymin / yStep) * yStep; y <= ymax; y += yStep) {
      ctx.strokeStyle = y === 0 ? '#81988e' : '#dde8df'
      line(xmin, y, xmax, y)
      ctx.textAlign = 'right'
      ctx.fillText(String(y), 29, py(y) + 4)
    }
    ctx.fillText('x', width - 4, height - 9)
    ctx.fillText('y', 28, 13)
    ctx.lineWidth = 2
    ctx.strokeStyle = '#a86b31'
    ctx.setLineDash([5, 5])
    line(xs[order[0]], slope * xs[order[0]] + intercept, xs[order.at(-1)!], slope * xs[order.at(-1)!] + intercept)
    ctx.setLineDash([])
    if (predictions) {
      ctx.strokeStyle = '#08795a'
      ctx.lineWidth = 3
      ctx.beginPath()
      order.forEach((i, j) => {
        if (j === 0) ctx.moveTo(px(xs[i]), py(predictions![i]))
        else ctx.lineTo(px(xs[i]), py(predictions![i]))
      })
      ctx.stroke()
    }
    for (const [x, y] of points) {
      ctx.beginPath()
      ctx.arc(px(x), py(y), 4.5, 0, 2 * Math.PI)
      ctx.fillStyle = '#163d39'
      ctx.fill()
      ctx.lineWidth = 1.5
      ctx.strokeStyle = 'white'
      ctx.stroke()
    }
  }
  const observer = new ResizeObserver(draw)
  observer.observe(canvas)
  canvas.setAttribute('aria-label', 'Điểm dữ liệu và đường hồi quy trong mặt phẳng x, y')
  draw()
  return {
    apply(frame) {
      const fitted = frame.tensors.find(t => t.tensorId === 1)
      const metrics = frame.tensors.find(t => t.tensorId === 2)
      if (!(fitted?.values instanceof Float32Array) || fitted.values.length !== xs.length ||
          !(metrics?.values instanceof Float32Array) || metrics.values.length !== 3) {
        throw new Error('Gói dữ liệu hồi quy không hợp lệ.')
      }
      predictions = fitted.values
      draw()
      const [w, b, loss] = metrics.values
      return [
        { label: 'Độ dốc w', value: w.toFixed(5) },
        { label: 'Hệ số chặn b', value: b.toFixed(5) },
        { label: 'MSE', value: loss.toExponential(3) },
      ]
    },
    dispose() { observer.disconnect() },
  }
}
export default mount

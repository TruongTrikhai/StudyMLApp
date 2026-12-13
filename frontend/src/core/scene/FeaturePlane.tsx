import './feature-plane.css'

interface Bounds { xmin: number; xmax: number; ymin: number; ymax: number }
const left = 35, top = 20, bottom = 230, rightMargin = 17
const format = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 3 })

export function featurePlane(bounds: Bounds, width = 352) {
  const right = width - rightMargin
  const px = (x: number) => left + (x - bounds.xmin) / (bounds.xmax - bounds.xmin) * (right - left)
  const py = (y: number) => bottom - (y - bounds.ymin) / (bounds.ymax - bounds.ymin) * (bottom - top)
  return { bounds, left, right, top, bottom, px, py, viewBox: `0 0 ${width} 264` }
}

// Keep Euclidean distances proportional on screen and leave room around the outermost markers.
export function fitPointPlane(points: number[][], { width = 480, radius = 0 } = {}) {
  const plotWidth = width - left - rightMargin, plotHeight = bottom - top
  const xs = points.map(([x]) => x), ys = points.map(([, y]) => y)
  const xmin = Math.min(...xs), xmax = Math.max(...xs), ymin = Math.min(...ys), ymax = Math.max(...ys)
  const midX = (xmin + xmax) / 2, midY = (ymin + ymax) / 2
  const span = Math.max((xmax - xmin) / plotWidth, (ymax - ymin) / plotHeight)
  const magnitude = Math.max(Math.abs(midX), Math.abs(midY))
  // Allow for float32 rounding of the transmitted center when data is far from the origin.
  const padding = Math.max(span * 0.12, magnitude * 2 ** -23 / plotHeight)
  const unit = Math.max(span > 0 ? span + 2 * padding : Math.max(1, magnitude) / plotHeight,
    (xmax - xmin + 2 * radius) / plotWidth, (ymax - ymin + 2 * radius) / plotHeight)
  return featurePlane({
    xmin: midX - unit * plotWidth / 2, xmax: midX + unit * plotWidth / 2,
    ymin: midY - unit * plotHeight / 2, ymax: midY + unit * plotHeight / 2,
  }, width)
}

function ticks(low: number, high: number) {
  const target = (high - low) / 4
  const power = 10 ** Math.floor(Math.log10(target))
  const step = ([1, 2, 5, 10].find(n => n * power >= target) ?? 10) * power
  const start = Math.ceil(low / step), end = Math.floor(high / step)
  return Array.from({ length: end - start + 1 }, (_, i) => (start + i) * step)
}

export function PlaneAxes({ plane, grid = false, xLabel = 'x₁', yLabel = 'x₂' }: {
  plane: ReturnType<typeof featurePlane>; grid?: boolean; xLabel?: string; yLabel?: string
}) {
  const { bounds, left, right, top, bottom, px, py } = plane
  return <>
    <g className="plane-ticks">
      {ticks(bounds.xmin, bounds.xmax).map(t => <g className="plane-x-tick" key={t}>
        {grid && <line className="plane-grid" x1={px(t)} x2={px(t)} y1={top} y2={bottom} />}
        <line x1={px(t)} x2={px(t)} y1={bottom} y2={bottom+4} /><text x={px(t)} y={bottom+16} textAnchor="middle">{format.format(t)}</text>
      </g>)}
      {yLabel && ticks(bounds.ymin, bounds.ymax).map(t => <g className="plane-y-tick" key={t}>
        {grid && <line className="plane-grid" x1={left} x2={right} y1={py(t)} y2={py(t)} />}
        <line x1={left-4} x2={left} y1={py(t)} y2={py(t)} /><text x={left-7} y={py(t)+4} textAnchor="end">{format.format(t)}</text>
      </g>)}
    </g>
    <g className="plane-axis-label"><text x={right} y={bottom+25}>{xLabel}</text><text x={left-17} y={top-7}>{yLabel}</text></g>
  </>
}

import type { Frame, Preset } from '../../registry'

export type Bounds = [number, number, number, number]
export type Point = [number, number]
export interface Field {
  rows: number; cols: number; bounds: Bounds; scores: Float32Array
  support: Uint8Array; pointScores: Float32Array
  contours: { level: number; paths: Point[][] }[]
  C: number; gamma: number
}

export function plotBounds(points: number[][]): Bounds {
  const xs = points.map(p => p[0]), ys = points.map(p => p[1])
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys)
  const dx = Math.max(0.5, (x1 - x0) * 0.2), dy = Math.max(0.5, (y1 - y0) * 0.2)
  return [x0 - dx, x1 + dx, y0 - dy, y1 + dy]
}

// Intersect the same grid triangles used by the 3D mesh and join shared edge crossings.
export function contourPaths(scores: Float32Array, rows: number, cols: number, bounds: Bounds, level: number) {
  const nodes = new Map<number, { point: Point; links: Set<number> }>()
  const [xmin, xmax, ymin, ymax] = bounds
  function crossing(a: number, b: number) {
    const t = (level - scores[a]) / (scores[b] - scores[a])
    const key = t === 0 ? a : t === 1 ? b : scores.length + Math.min(a, b) * scores.length + Math.max(a, b)
    if (!nodes.has(key)) {
      const col = (1 - t) * (a % cols) + t * (b % cols)
      const row = (1 - t) * Math.floor(a / cols) + t * Math.floor(b / cols)
      nodes.set(key, { point: [xmin + col / (cols - 1) * (xmax - xmin), ymin + row / (rows - 1) * (ymax - ymin)], links: new Set() })
    }
    return key
  }
  function triangle(a: number, b: number, c: number) {
    const belowA = scores[a] < level, belowB = scores[b] < level, belowC = scores[c] < level
    if (belowA === belowB && belowB === belowC) return
    const first = belowA !== belowB ? crossing(a, b) : crossing(a, c)
    const second = belowB !== belowC ? crossing(b, c) : crossing(a, c)
    if (first !== second) {
      nodes.get(first)!.links.add(second)
      nodes.get(second)!.links.add(first)
    }
  }
  for (let row = 0; row < rows - 1; row++) {
    for (let col = 0; col < cols - 1; col++) {
      const a = row * cols + col, d = a + cols + 1
      triangle(a, a + 1, d)
      triangle(a, d, a + cols)
    }
  }
  const paths: Point[][] = []
  function trace(start: number) {
    let current = start
    const path = [nodes.get(start)!.point]
    while (nodes.get(current)!.links.size) {
      const next = nodes.get(current)!.links.values().next().value!
      nodes.get(current)!.links.delete(next)
      nodes.get(next)!.links.delete(current)
      path.push(nodes.get(next)!.point)
      current = next
    }
    paths.push(path)
  }
  for (const [key, node] of nodes) if (node.links.size === 1) trace(key)
  for (const [key, node] of nodes) while (node.links.size) trace(key)
  return paths
}

export function readField(frame: Frame, count: number): Field {
  const tensor = (id: number) => frame.tensors.find(t => t.tensorId === id)
  const grid = tensor(1), range = tensor(2)?.values, support = tensor(3)?.values
  const pointScores = tensor(4)?.values, params = tensor(5)?.values
  if (!(grid?.values instanceof Float32Array) || grid.shape.length !== 2 || grid.shape.some(n => n < 2) ||
      !(range instanceof Float32Array) || range.length !== 4 || !(support instanceof Uint8Array) || support.length !== count ||
      !(pointScores instanceof Float32Array) || pointScores.length !== count || !(params instanceof Float32Array) || params.length !== 2) {
    throw new Error('Gói dữ liệu SVM không hợp lệ.')
  }
  const bounds: Bounds = [range[0], range[1], range[2], range[3]]
  const [rows, cols] = grid.shape
  const scores = grid.values
  const contours = [-1, 1, 0].map(level => ({ level, paths: contourPaths(scores, rows, cols, bounds, level) }))
  return { rows, cols, scores, bounds, support, pointScores, contours, C: params[0], gamma: params[1] }
}

export function metrics(field: Field, preset: Preset) {
  const correct = preset.dataset.filter((p, i) => Number(field.pointScores[i] >= 0) === p[2]).length
  const items = [
    { label: 'Vectơ hỗ trợ', value: String(field.support.reduce((sum, n) => sum + n, 0)) },
    { label: 'Phân lớp đúng', value: correct + '/' + preset.dataset.length },
    { label: 'C đã áp dụng', value: field.C.toFixed(1) },
  ]
  if (preset.params?.kernel === 'rbf') items.push({ label: 'γ đã áp dụng', value: field.gamma.toFixed(1) })
  return items
}

import type { CartNode } from './tree'

export interface Bounds {
  xmin: number
  xmax: number
  ymin: number
  ymax: number
}
export type LeafRegion = Bounds & { leaf: number; label: number }
export type SplitLine = { x1: number; y1: number; x2: number; y2: number }

function axisBounds(values: number[]) {
  const low = Math.min(...values), high = Math.max(...values)
  const pad = high > low ? (high - low) * 0.14 : Math.max(0.5, Math.abs(low) * 0.14)
  return [low - pad, high + pad]
}

// The root covers the plot. Each descendant inherits the other three sides of its parent.
export function partitionTree(nodes: CartNode[], bounds: Bounds) {
  const regions: LeafRegion[] = []
  const splits: SplitLine[] = []
  const nodeBounds: Bounds[] = []
  const stack = [{ id: 0, bounds }]
  while (stack.length) {
    const { id, bounds: box } = stack.pop()!
    const node = nodes[id]
    nodeBounds[id] = box
    if (node.left === -1) {
      regions.push({ ...box, leaf: id, label: node.label })
      continue
    }
    const t = node.threshold
    if (node.feature === 0) {
      splits.push({ x1: t, y1: box.ymin, x2: t, y2: box.ymax })
      stack.push({ id: node.right, bounds: { ...box, xmin: t } }, { id: node.left, bounds: { ...box, xmax: t } })
    } else {
      splits.push({ x1: box.xmin, y1: t, x2: box.xmax, y2: t })
      stack.push({ id: node.right, bounds: { ...box, ymin: t } }, { id: node.left, bounds: { ...box, ymax: t } })
    }
  }
  return { regions, splits, nodeBounds }
}

const palette = [158, 30, 255, 195, 335]

// Inputs are the float32 coordinates actually evaluated by the fitted model.
export function* decisionPath(nodes: CartNode[], point: { x: number; y: number }) {
  let node = nodes[0]
  while (true) {
    yield node
    if (node.left === -1) return
    const coordinate = node.feature === 0 ? point.x : point.y
    node = nodes[coordinate <= node.threshold ? node.left : node.right]
  }
}

export function decisionMap(nodes: CartNode[], dataset: number[][]) {
  // scikit-learn casts features to float32 before comparing them with float64 thresholds.
  const points = dataset.map(([x, y, label]) => ({ x: Math.fround(x), y: Math.fround(y), label }))
  const [xmin, xmax] = axisBounds(points.map(p => p.x))
  const [ymin, ymax] = axisBounds(points.map(p => p.y))
  const bounds = { xmin, xmax, ymin, ymax }
  const classes = [...new Set(points.map(p => p.label))].sort((a, b) => a - b)
  const colors = new Map(classes.map((label, i) => {
    const hue = palette[i] ?? (52 + (i - palette.length) * 137.5) % 360
    return [label, { fill: `hsl(${hue}, 49%, 86%)`, ink: `hsl(${hue}, 56%, 32%)` }]
  }))
  let correct = 0
  const counts = nodes.map(() => new Map<number, number>())
  for (const point of points) {
    for (const node of decisionPath(nodes, point)) {
      const histogram = counts[node.id]
      histogram.set(point.label, (histogram.get(point.label) ?? 0) + 1)
      if (node.left === -1 && node.label === point.label) correct++
    }
  }
  const gini = counts.map((histogram, id) =>
    1 - [...histogram.values()].reduce((sum, count) => sum + (count / nodes[id].samples) ** 2, 0))
  return { ...partitionTree(nodes, bounds), bounds, points, colors, correct, counts, gini }
}

export type DecisionMap = ReturnType<typeof decisionMap>

import type { Frame } from '../../registry'

export const roles = ['Pending', 'Core', 'Border', 'Noise'] as const
const events = ['noise', 'start', 'expand', 'finish'] as const

export function readScan(frame: Frame, count: number) {
  function vector(id: number, dtype: 'u8' | 'f32', length: number) {
    const t = frame.tensors.find(tensor => tensor.tensorId === id)
    if (t?.dtype === dtype && t.shape.length === 1 && t.shape[0] === length && t.values.length === length)
      return t.values
  }
  const labels = vector(1, 'f32', count), kinds = vector(2, 'u8', count), counts = vector(3, 'f32', count)
  const state = vector(4, 'f32', 4), changes = vector(6, 'u8', count)
  if (!labels || !kinds || !counts || !state || !changes) return null
  const [eps, minimum, event, focus] = state
  const index = (i: number) => Number.isInteger(i) && i >= 0 && i < count
  const action = events[event]
  if (!action || !index(focus) || !(eps > 0 && Number.isFinite(eps)) ||
      !Number.isInteger(minimum) || minimum < 1) return null
  const neighbors = vector(5, 'f32', counts[focus])
  if (!neighbors || !neighbors.includes(focus) || !neighbors.every((i, j) => index(i) && (!j || i > neighbors[j-1]))) return null

  const totals = [0, 0, 0, 0]
  const clusters = new Map<number, number[]>()
  const added: number[] = [], promoted: number[] = []
  for (let i = 0; i < count; i++) {
    const label = labels[i], kind = kinds[i]
    if (!Number.isInteger(counts[i]) || counts[i] < 1 || counts[i] > count || changes[i] > 2 ||
        kind > 3 || (kind === 0 ? label !== -2 || action === 'finish' : kind === 3 ? label !== -1 : !index(label)) ||
        (kind !== 0 && (kind === 1) !== (counts[i] >= minimum))) return null
    totals[kind]++
    if (label >= 0) {
      if (!clusters.has(label)) clusters.set(label, [])
      clusters.get(label)!.push(i)
      if (changes[i]) added.push(i)
      if (changes[i] === 2) promoted.push(i)
    }
  }
  return { labels, kinds, counts, eps, minimum, action, focus, neighbors, changes, totals, clusters, added, promoted }
}

export function neighborhood(data: number[][], point: number, eps: number) {
  const [x, y] = data[point]
  return data.flatMap(([a, b], i) => Math.hypot(a - x, b - y) <= eps ? [i] : [])
}

export function pointList(indices: ArrayLike<number>) {
  return Array.from(indices, i => 'P' + (i + 1)).join(', ')
}

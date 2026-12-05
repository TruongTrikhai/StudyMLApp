import type { Frame } from '../../registry'

export interface CartNode {
  id: number
  feature: number
  threshold: number
  left: number
  right: number
  label: number
  samples: number
}

export function readTree(frame: Frame): CartNode[] {
  const meta = frame.tensors.find(tensor => tensor.tensorId === 1)
  const cuts = frame.tensors.find(tensor => tensor.tensorId === 2)
  if (!meta || meta.dtype !== 'f32' || meta.shape.length !== 2 || meta.shape[1] !== 5 ||
      !cuts || cuts.dtype !== 'u8' || cuts.shape.length !== 2 || cuts.shape[1] !== 8 ||
      cuts.shape[0] !== meta.shape[0] || meta.shape[0] < 1) {
    throw new Error('The CART packet is missing the node table or split thresholds.')
  }
  const count = meta.shape[0]
  const validChild = (id: number) => Number.isInteger(id) && id >= 0 && id < count
  const thresholds = new DataView(cuts.values.buffer, cuts.values.byteOffset, cuts.values.byteLength)
  return Array.from({ length: count }, (_, id) => {
    const [feature, left, right, label, samples] = meta.values.subarray(id * 5, id * 5 + 5)
    const threshold = thresholds.getFloat64(id * 8, true)
    const leaf = left === -1 && right === -1
    if ((!leaf && (!validChild(left) || !validChild(right) || (feature !== 0 && feature !== 1) || !Number.isFinite(threshold))) ||
        !Number.isInteger(label) || !Number.isInteger(samples) || samples < 1) {
      throw new Error('The CART tree contains an invalid node.')
    }
    return { id, feature, threshold, left, right, label, samples }
  })
}

// Give leaves distinct columns from left to right, then center each parent over its children.
export function positionTree(nodes: CartNode[]) {
  const positions: { x: number; y: number }[] = []
  const order: number[] = []
  const stack = [{ id: 0, depth: 0 }]
  let leafX = 0
  while (stack.length) {
    const { id, depth } = stack.pop()!
    if (positions[id]) throw new Error('The CART tree contains a repeated node.')
    const { left, right } = nodes[id]
    positions[id] = { x: 0, y: depth * 116 }
    order.push(id)
    if (left === -1) {
      positions[id].x = leafX
      leafX += 140
    } else {
      stack.push({ id: right, depth: depth + 1 }, { id: left, depth: depth + 1 })
    }
  }
  if (order.length !== nodes.length) throw new Error('The CART tree contains a disconnected node.')
  for (const id of order.reverse()) {
    const { left, right } = nodes[id]
    if (left !== -1) positions[id].x = (positions[left].x + positions[right].x) / 2
  }
  return positions
}

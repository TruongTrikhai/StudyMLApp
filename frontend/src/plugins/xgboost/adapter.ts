import type { Frame } from '../../registry'

export function readBoost(frame: Frame, count: number) {
  function vector(id: number, ...lengths: number[]) {
    const tensor = frame.tensors.find(t => t.tensorId === id)
    if (tensor?.dtype === 'f32' && tensor.shape.length === 1 && lengths.includes(tensor.shape[0]) &&
        tensor.values.length === tensor.shape[0] && tensor.values.every(Number.isFinite)) return tensor.values
  }
  const round = frame.stepId
  const prediction = vector(1, count), previous = vector(2, count), residual = vector(3, count)
  const stats = vector(4, 3), tree = round === 0 ? vector(5, 0) : vector(5, 1, 3)
  if (!prediction || !previous || !residual || !stats || !tree) return null
  const [rounds, rate, rmse] = stats
  if (!Number.isInteger(rounds) || rounds < 1 || rounds > 12 || round > rounds ||
      rate < 0.1 || rate > 1 || rmse < 0) return null
  const split = tree.length === 3 ? tree[0] : null
  const leafIndex = (x: number) => split !== null && Math.fround(x) >= split ? 1 : 0
  const contribution = (x: number) => split === null ? tree[0] ?? 0 : tree[1 + leafIndex(x)]
  return { round, rounds, rate, rmse, prediction, previous, residual, tree, split, leafIndex, contribution }
}

export type BoostStep = NonNullable<ReturnType<typeof readBoost>>

const number = new Intl.NumberFormat('en-US', { maximumFractionDigits: 3 })
export const fmt = (n: number) => Math.abs(n) < 0.0005 ? '0' : number.format(n)
export const signed = (n: number) => (n >= 0.0005 ? '+' : '') + fmt(n)

export function summarizeLeaves(data: number[][], step: BoostStep) {
  if (!step.round) return []
  const { split, tree } = step
  const rules = split === null ? ['All points'] : ['x < ' + fmt(split), 'x ≥ ' + fmt(split)]
  const leaves = rules.map((rule, i) => ({
    rule, members: [] as number[], sum: 0, change: tree[split === null ? 0 : 1 + i],
  }))
  data.forEach(([x, y], i) => {
    const leaf = leaves[step.leafIndex(x)]
    leaf.members.push(i)
    // Changes are fitted to residuals BEFORE this tree. The residual tensor is post-update.
    leaf.sum += Math.fround(y) - step.previous[i]
  })
  return leaves
}

// Histogram cuts in these one-feature examples start at the first x in the right leaf.
// Keep the steps horizontal so the vertical marks show only the remaining errors.
export function predictionPath(data: number[][], values: ArrayLike<number>, plane: {
  px: (x: number) => number; py: (y: number) => number; left: number; right: number
}) {
  const order = data.map((_, i) => i).sort((a, b) => data[a][0] - data[b][0])
  let path = 'M' + plane.left + ' ' + plane.py(values[order[0]])
  for (let j = 1; j < order.length; j++) {
    const i = order[j]
    if (values[i] === values[order[j - 1]]) continue
    const x = plane.px(data[i][0])
    path += 'H' + x + 'M' + x + ' ' + plane.py(values[i])
  }
  return path + 'H' + plane.right
}

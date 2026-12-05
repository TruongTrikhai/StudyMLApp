import assert from 'node:assert/strict'
import test from 'node:test'
import { positionTree, readTree } from '../src/plugins/cart/tree.ts'
import { decisionMap, decisionPath } from '../src/plugins/cart/regions.ts'
import type { Frame } from '../src/registry/index.ts'

function frameFor(rows: number[][], thresholds: number[]): Frame {
  const bytes = new Uint8Array(16 + rows.length * 8).subarray(16)
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  thresholds.forEach((value, id) => view.setFloat64(id * 8, value, true))
  return { sessionId: 1, stepId: 0, tensors: [
    { tensorId: 1, dtype: 'f32', shape: [rows.length, 5], values: Float32Array.from(rows.flat()) },
    { tensorId: 2, dtype: 'u8', shape: [rows.length, 8], values: bytes },
  ] }
}

test('keeps the original float64 split and lays out children by branch, independent of row order', () => {
  const cut = 16 + 3 * 2 ** -20
  assert.notEqual(Math.fround(cut), cut)
  const tree = readTree(frameFor([[1, 2, 1, -7, 8], [-2, -1, -1, 42, 3], [-2, -1, -1, -7, 5]], [cut, -2, -2]))
  assert.equal(tree[0].threshold, cut)
  assert.deepEqual(tree.map(({ label, samples }) => [label, samples]), [[-7, 8], [42, 3], [-7, 5]])
  const [root, right, left] = positionTree(tree)
  assert.ok(left.x < root.x && root.x < right.x)
  assert.equal(root.x, (left.x + right.x) / 2)
  assert.ok(left.y > root.y)
  assert.equal(left.y, right.y)
})

test('a single leaf is positioned as the root and retains its predicted class and all samples', () => {
  const [leaf] = readTree(frameFor([[-2, -1, -1, -4, 9]], [-2]))
  assert.equal(leaf.label, -4)
  assert.equal(leaf.samples, 9)
  assert.deepEqual(positionTree([leaf]), [{ x: 0, y: 0 }])
})

test('rejects repeated nodes and disconnected rows', () => {
  const leaf = [-2, -1, -1, 1, 1]
  const repeated = readTree(frameFor([[0, 0, 1, 1, 2], leaf], [1, -2]))
  assert.throws(() => positionTree(repeated), /repeated node/)
  const disconnected = readTree(frameFor([leaf, leaf], [-2, -2]))
  assert.throws(() => positionTree(disconnected), /disconnected node/)
})

test('successive splits only divide their own parent, even when the same class occurs in two leaves', () => {
  const data = [[-3, -2, 7], [2, -1, -4], [2, 3, 7]]
  const leaf = (label: number) => [-2, -1, -1, label, 1]
  const tree = readTree(frameFor([[0, 1, 2, 7, 3], leaf(7), [1, 3, 4, -4, 2], leaf(-4), leaf(7)], [0.5, -2, 1, -2, -2]))
  const { bounds, splits, regions, correct } = decisionMap(tree, data)
  assert.equal(correct, 3)
  assert.deepEqual(splits, [
    { x1: 0.5, y1: bounds.ymin, x2: 0.5, y2: bounds.ymax },
    { x1: 0.5, y1: 1, x2: bounds.xmax, y2: 1 },
  ])
  function leavesAt(x: number, y: number) {
    return regions.filter(r => r.xmin < x && x <= r.xmax && r.ymin < y && y <= r.ymax).map(r => [r.leaf, r.label])
  }
  assert.deepEqual(leavesAt(0.5, 2), [[1, 7]])
  assert.deepEqual(leavesAt(2, 1), [[3, -4]])
  assert.deepEqual(leavesAt(2, 1.01), [[4, 7]])
  assert.deepEqual(leavesAt(-2, -1), [[1, 7]])
})

test('shows one full region for constant features and keeps exact cuts between adjacent float32 values', () => {
  const single = readTree(frameFor([[-2, -1, -1, -7, 1]], [-2]))
  const constant = decisionMap(single, [[1e30, 1e30, -7]])
  assert.deepEqual(constant.regions, [{ ...constant.bounds, leaf: 0, label: -7 }])
  assert.ok(constant.bounds.xmin < constant.points[0].x && constant.bounds.xmax > constant.points[0].x)
  assert.equal(constant.splits.length, 0)
  const cut = 16 + 3 * 2 ** -20
  const tree = readTree(frameFor([[0, 1, 2, -1, 3], [-2, -1, -1, -1, 1], [-2, -1, -1, 9, 2]], [cut, -2, -2]))
  const map = decisionMap(tree, [[16 + 2 ** -19, 0, -1], [16 + 2 ** -18, 0, 9], [cut, 0, 9]])
  assert.equal(map.correct, 3)
  assert.equal(map.regions[0].xmax, cut)
  assert.equal(map.regions[1].xmin, cut)
})

test('point paths, node extents and Gini use the same training samples including threshold ties', () => {
  const leaf = (label: number, n: number) => [-2, -1, -1, label, n]
  const nodes = readTree(frameFor([[0, 1, 2, -3, 6], leaf(-3, 3), [1, 3, 4, 8, 3],
    leaf(8, 1), leaf(19, 2)], [0, -2, 1, -2, -2]))
  const data = [[-2, 3, -3], [0, 5, -3], [0, 1, -3], [3, 1, 8], [3, 2, 19], [2, 3, 19]]
  const map = decisionMap(nodes, data)
  assert.deepEqual(map.points.map(p => [...decisionPath(nodes, p)].map(n => n.id)),
    [[0,1], [0,1], [0,1], [0,2,3], [0,2,4], [0,2,4]])
  assert.deepEqual([...map.counts[2]], [[8,1], [19,2]])
  assert.ok(Math.abs(map.gini[0] - 11/18) < 1e-12)
  assert.ok(Math.abs(map.gini[2] - 4/9) < 1e-12)
  assert.equal(map.gini[4], 0)
  assert.deepEqual(map.nodeBounds[2], { ...map.bounds, xmin: 0 })
  assert.deepEqual(map.nodeBounds[4], { ...map.bounds, xmin: 0, ymin: 1 })
})

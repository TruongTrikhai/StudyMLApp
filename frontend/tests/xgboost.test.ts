import { test } from 'node:test'
import assert from 'node:assert/strict'
import { predictionPath, readBoost, summarizeLeaves } from '../src/plugins/xgboost/adapter.ts'

function frame(stepId = 1, tree = [4, -1, 2]) {
  const vectors = [[4, 7], [5, 5], [-1, 1], [6, 0.5, 1], tree]
  return { sessionId: 1, stepId, tensors: vectors.map((values, index) => ({
    tensorId: index + 1, dtype: 'f32' as const, values: Float32Array.from(values), shape: [values.length],
  })) }
}

test('XGBoost sends points equal to the cut to the right and uses the scaled leaf value once', () => {
  const fit = readBoost(frame(), 2)!
  assert.equal(fit.contribution(3.99), -1)
  assert.equal(fit.contribution(4), 2)
  assert.equal(fit.contribution(7), 2)
  assert.equal(readBoost(frame(1, [0.2]), 2)!.contribution(5), Math.fround(0.2))
  assert.equal(readBoost(frame(0, []), 2)!.contribution(1), 0)
})

test('XGBoost draws horizontal segments with a break at the first x of each new leaf', () => {
  const axes = { left: 0, right: 10, px: (x: number) => x * 2, py: (y: number) => 10 - y }
  const data = [[3, 1], [1, 2], [2, 3], [4, 4]]
  assert.equal(predictionPath(data, [6, 2, 2, 6], axes), 'M0 8H6M6 4H10')
  assert.equal(predictionPath(data, [2, 2, 2, 2], axes), 'M0 8H10')
})

test('XGBoost fits the leaf correction to previous residuals and preserves input order at the cut', () => {
  const data = [[4, 7], [1, 1], [7, 9], [2, 3]]
  const snapshot = frame(1, [4, -1, 1])
  const vectors = [[6, 4, 6, 4], [5, 5, 5, 5], [1, -3, 3, -1]]
  vectors.forEach((values, i) => {
    snapshot.tensors[i].values = Float32Array.from(values)
    snapshot.tensors[i].shape = [4]
  })
  const fit = readBoost(snapshot, 4)!
  const leaves = summarizeLeaves(data, fit)
  assert.deepEqual(leaves, [
    { rule: 'x < 4', change: -1, members: [1, 3], sum: -6 },
    { rule: 'x ≥ 4', change: 1, members: [0, 2], sum: 6 },
  ])
  for (const leaf of leaves) assert.equal(fit.rate * leaf.sum / (leaf.members.length + 1), leaf.change)
})

test('XGBoost distinguishes the initial mean from a tree with a single leaf', () => {
  const data = [[1, 3], [2, 7]]
  assert.deepEqual(summarizeLeaves(data, readBoost(frame(0, []), 2)!), [])
  assert.deepEqual(summarizeLeaves(data, readBoost(frame(1, [0]), 2)!), [
    { rule: 'All points', change: 0, members: [0, 1], sum: 0 },
  ])
})

test('XGBoost rejects corrupt frames, invalid trees and inconsistent round counts', () => {
  assert.equal(readBoost(frame(), 3), null)
  assert.equal(readBoost(frame(0), 2), null)
  assert.equal(readBoost(frame(7), 2), null)
  assert.equal(readBoost(frame(1, []), 2), null)
  assert.equal(readBoost(frame(1, [1, 2]), 2), null)
  assert.equal(readBoost(frame(1, [NaN]), 2), null)
  const invalid = frame()
  invalid.tensors[3].values[2] = -1
  assert.equal(readBoost(invalid, 2), null)
})

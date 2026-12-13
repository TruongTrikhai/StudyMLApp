import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readScan, neighborhood } from '../src/plugins/dbscan/adapter.ts'
import presets from '../src/plugins/dbscan/presets.ts'

const frame = () => {
  const f32 = (tensorId: number, items: number[]) => ({
    tensorId, dtype: 'f32' as const, shape: [items.length], values: Float32Array.from(items),
  })
  const u8 = (tensorId: number, items: number[]) => ({
    tensorId, dtype: 'u8' as const, shape: [items.length], values: Uint8Array.from(items),
  })
  return { sessionId: 20, stepId: 1, tensors: [
    f32(1, [0, 0, 0, 0, 0, -2, -2, -2]), u8(2, [2, 1, 2, 2, 2, 0, 0, 0]),
    f32(3, [2, 5, 2, 2, 3, 3, 3, 2]), f32(4, [1, 4, 1, 1]),
    f32(5, [0, 1, 2, 3, 4]), u8(6, [2, 1, 1, 1, 1, 0, 0, 0]),
  ] }
}

test('DBSCAN counts each sample, including duplicates and the radius boundary', () => {
  const points = presets[0].dataset
  assert.deepEqual(neighborhood(points, 0, 1), [0, 1, 2, 3, 4])
  assert.deepEqual(neighborhood(points, 11, 1), [11])
  assert.deepEqual(neighborhood(points, 11, 2), [5, 8, 11])
  assert.deepEqual(neighborhood([[0, 0], [0, 0], [3, 4], [3, 4.01]], 0, 5), [0, 1, 2])
})

test('DBSCAN identifies members, promoted noise and pending points on a replayed frame', () => {
  const result = readScan(frame(), 8)!
  assert.equal(result.action, 'start')
  assert.deepEqual(result.totals, [3, 1, 4, 0])
  assert.deepEqual(result.clusters.get(0), [0, 1, 2, 3, 4])
  assert.deepEqual(result.added, [0, 1, 2, 3, 4])
  assert.deepEqual(result.promoted, [0])
  assert.deepEqual(Array.from(result.neighbors), neighborhood(presets[1].dataset, result.focus, result.eps))
})

test('DBSCAN rejects a mismatched frame, inconsistent classifications or invalid neighbors', () => {
  assert.equal(readScan(frame(), 9), null)
  for (const [tensor, slot, value] of [
    [0, 0, -1], [1, 1, 2], [2, 0, 9], [3, 0, NaN], [3, 2, 3], [3, 3, 9], [4, 0, 1], [4, 4, 8], [5, 0, 3],
  ]) {
    const corrupt = frame()
    corrupt.tensors[tensor].values[slot] = value
    assert.equal(readScan(corrupt, 8), null)
  }
})

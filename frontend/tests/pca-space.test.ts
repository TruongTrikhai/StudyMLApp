import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Vector3 } from 'three'
import { pcaSpace } from '../src/plugins/pca/space.ts'

test('PCA markers share the centered basis and stay in place when axes and scores reverse', () => {
  const mean = [1e9 + 0.125, -2, 3]
  const basis = [2/3, 2/3, 1/3, 1/3, -2/3, 2/3, 2/3, -1/3, -2/3]
  const offsets = [[-4, -2.5, -5], [4, 2.5, 5]]
  const dataset = offsets.map(p => p.map((value, j) => mean[j] + value))
  const radius = Math.hypot(...offsets[0])
  const near = (actual: number[], expected: number[]) => actual.forEach((value, i) =>
    assert.ok(Math.abs(value - expected[i]) < 1e-6, value + ' ≠ ' + expected[i]))
  for (const signs of [[1, 1, 1], [-1, 1, -1]]) {
    const axes = Float32Array.from(basis, (value, i) => value * signs[Math.floor(i / 3)])
    const scores = Float32Array.from([-6, -3, 1.5, 6, 3, -1.5], (value, i) => value * signs[i % 3])
    const space = pcaSpace(dataset, axes, scores)
    for (let i = 0; i < dataset.length; i++) {
      const foot = i === 0 ? [-5, -2, -4] : [5, 2, 4]
      near(space.points[i].clone().multiplyScalar(radius).toArray(), offsets[i])
      for (const t of [0, 0.25, 0.5, 1, 0]) {
        const expected = offsets[i].map((value, j) => (1 - t) * value + t * foot[j])
        near(space.positionAt(i, t, new Vector3()).multiplyScalar(radius).toArray(), expected)
        near(space.coordinatesAt(i, t), expected.map((value, j) => value + mean[j]))
      }
    }
  }
})

test('a constant cloud stays at the axes origin with a visible plane', () => {
  const point = [0.1, 4, -2]
  const space = pcaSpace([point, point], [1,0,0, 0,1,0, 0,0,1], [0,0,0, 0,0,0])
  assert.ok(space.halfSizes.every(size => size > 0))
  assert.deepEqual(space.points[0].toArray(), [0, 0, 0])
  for (const t of [0, 0.5, 1]) {
    assert.deepEqual(space.positionAt(0, t, new Vector3()).toArray(), [0, 0, 0])
    assert.deepEqual(space.coordinatesAt(0, t), point)
  }
})

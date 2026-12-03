import test from 'node:test'
import assert from 'node:assert/strict'
import { contourPaths } from '../src/plugins/svm/field.ts'

test('linear decision and both margins meet the edges at the analytical positions', () => {
  const scores = Float32Array.from([-2, 0, 2, -2, 0, 2, -2, 0, 2])
  for (const level of [-1, 0, 1]) {
    const paths = contourPaths(scores, 3, 3, [-2, 2, -1, 1], level)
    assert.equal(paths.length, 1)
    const path = paths[0]
    assert.ok(path.every(([x]) => x === level))
    assert.deepEqual([path[0][1], path.at(-1)![1]].sort((a, b) => a - b), [-1, 1])
  }
})

test('closed nonlinear contour and an absent margin', () => {
  const scores = Float32Array.from([-1, -1, -1, -1, 1, -1, -1, -1, -1])
  const paths = contourPaths(scores, 3, 3, [-1, 1, -1, 1], 0)
  assert.equal(paths.length, 1)
  assert.deepEqual(paths[0][0], paths[0].at(-1))
  assert.ok(paths[0].length > 4)
  assert.deepEqual(contourPaths(scores, 3, 3, [-1, 1, -1, 1], 2), [])
})

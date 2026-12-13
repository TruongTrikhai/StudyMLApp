import assert from 'node:assert/strict'
import { test } from 'node:test'
import { coordinateScores } from '../src/plugins/ridge-lasso/adapter.ts'
import { constraintGeometry, errorContour } from '../src/plugins/ridge-lasso/geometry.ts'
import presets from '../src/plugins/ridge-lasso/presets.ts'

const baseline = [2, 0.25]
const near = (actual: number, expected: number) =>
  assert.ok(Math.abs(actual - expected) < 1e-10, actual + ' differs from ' + expected)

test('each pair shares its data and exposes the same 81 penalty levels and useful stops', () => {
  assert.equal(presets.length, 4)
  for (const [index, stops] of [[0, [0, 0.2, 0.25, 2]], [2, [0, 0.45, 0.5, 1.5]]] as const) {
    const [ridge, lasso] = presets.slice(index, index + 2)
    assert.deepEqual([ridge.params?.mode, lasso.params?.mode], ['ridge', 'lasso'])
    assert.deepEqual(ridge.dataset, lasso.dataset)
    assert.deepEqual(ridge.hyperparameters, lasso.hyperparameters)
    const slider = ridge.hyperparameters![0]
    assert.deepEqual([slider.min, slider.max, slider.step, slider.initial], [0, 4, 0.05, 1])
    assert.deepEqual(slider.quickValues, stops)
  }
})

test('coordinate scores distinguish a zero second weight from a zero first weight', () => {
  for (const [index, weights, predictions, expected] of [
    [1, [1.75, 0], [-1.75, -1.75, 1.75, 1.75], [2, 0.25]],
    [3, [0, -1], [4, 2, 4, 2], [0.5, -1.5]],
  ] as const) {
    const fit = { weights: Float32Array.from(weights), predictions: Float32Array.from(predictions) }
    assert.deepEqual(coordinateScores(presets[index].dataset, fit), expected)
  }
})

test('the fitted norm sets the radius and both constraint plots keep the same axes', () => {
  const ridge = constraintGeometry(false, [1.6, 0.2], baseline)
  const lasso = constraintGeometry(true, [1.8, 0.05], baseline)
  near(ridge.radius, Math.sqrt(2.6))
  near(lasso.radius, 1.85)
  assert.equal(ridge.tick, lasso.tick)
  assert.equal(constraintGeometry(true, baseline, baseline).tick, ridge.tick)
  assert.deepEqual(constraintGeometry(true, [0, 0], baseline), { radius: 0, tick: ridge.tick })
  near(constraintGeometry(true, [-1.8, 0.05], [-2, 0.25]).radius, 1.85)
  assert.ok(constraintGeometry(false, [0, 0], [0, 0]).tick > 0)
})

test('the preset error curve touches the Ridge disk and passes through the Lasso corner', () => {
  const data = presets[0].dataset
  const ridge = errorContour(data, [1.6, 0.2], baseline)!
  near(ridge.rx, ridge.ry)
  near(ridge.rx + Math.hypot(1.6, 0.2), Math.hypot(...baseline))
  const lasso = errorContour(data, [1.75, 0], baseline)!
  near(lasso.rx, Math.hypot(0.25, 0.25))
  assert.equal(errorContour(data, baseline, baseline), null)
  assert.equal(errorContour([[1, 1], [2, 2], [3, 3]], [1, 0], baseline), null)
})

test('points around a rotated error ellipse have the same error with an unpenalized intercept', () => {
  const rows = [[1, 3], [2, 2], [3, 5], [5, 9], [8, 7], [9, 10]]
  const fit = [1.4, -0.1]
  const { rx, ry, angle } = errorContour(rows, fit, baseline)!
  function error([w1, w2]: number[]) {
    const residuals = rows.map(([a, b]) => a * (w1 - baseline[0]) + b * (w2 - baseline[1]))
    const mean = residuals.reduce((sum, value) => sum + value, 0) / rows.length
    return residuals.reduce((sum, value) => sum + (value - mean) ** 2, 0)
  }
  for (let i = 0; i < 32; i++) {
    const x = rx * Math.cos(i * Math.PI / 16), y = ry * Math.sin(i * Math.PI / 16)
    near(error([baseline[0] + x * Math.cos(angle) - y * Math.sin(angle),
      baseline[1] + x * Math.sin(angle) + y * Math.cos(angle)]), error(fit))
  }
})

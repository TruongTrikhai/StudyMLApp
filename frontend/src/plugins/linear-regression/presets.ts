import type { Preset } from '../../registry'

const linear: Preset = {
  name: 'Linear Regression · 7 points on y = 2x + 1',
  dataset: [[-3, -5], [-2, -3], [-1, -1], [0, 1], [1, 3], [2, 5], [3, 7]],
  camera: 'fit',
  legend: [
    { mark: 'point', label: 'Observations' },
    { mark: 'line', label: 'Predictions' },
    { mark: 'dashed', label: 'Reference line' },
  ],
}

export default [linear, {
  name: 'Logistic Regression · binary classification',
  camera: 'fit',
  params: { mode: 'logistic' },
  dataset: [
    [-2, -1, 0], [-2, 1, 0], [-1, -2, 0], [0, -1, 0], [1, -2, 0],
    [-1, 2, 1], [0, 1, 1], [1, 0, 1], [2, 1, 1], [2, 2, 1],
  ],
  hyperparameters: [{ key: 'threshold', label: 'Classification threshold', min: 0.05, max: 0.95, step: 0.01, initial: 0.5 }],
  legend: [
    { mark: 'class-zero', label: 'Class 0' }, { mark: 'class-one', label: 'Class 1' },
    { mark: 'dashed', label: 'Decision boundary' },
  ],
}, {
  ...linear,
  name: 'Linear Regression · 1,200 points',
  dataset: Array.from({ length: 1200 }, (_, i) => {
    const x = -3 + 6 * i / 1199
    return [x, 2 * x + 1 + 0.4 * Math.sin(i)]
  }),
}] satisfies Preset[]

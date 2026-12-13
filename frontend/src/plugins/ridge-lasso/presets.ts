import type { Preset } from '../../registry'
import samples from '../../../../tests/fixtures/ridge-lasso.json' with { type: 'json' }

function pair(dataset: number[][], label: string, quickValues: number[], ridge: string, lasso: string): Preset[] {
  const hyperparameters = [
    { key: 'alpha', label: 'Penalty α', min: 0, max: 4, step: 0.05, initial: 1, quickValues },
  ]
  return [
    { name: 'Ridge · ' + (label || 'L2 penalty'), camera: 'fit', dataset, params: { mode: 'ridge' },
      hyperparameters, inputDescription: ridge },
    { name: 'Lasso · ' + (label || 'L1 penalty'), camera: 'fit', dataset, params: { mode: 'lasso' },
      hyperparameters, inputDescription: lasso },
  ]
}

export default [
  ...pair(samples.square, '', [0, 0.2, 0.25, 2],
    'At α = 1 the disk touches the error curve at (1.6, 0.2). Compare this with the least-squares fit (2, 0.25).',
    'Try α = 0.20, then 0.25. The fit reaches the right corner of the diamond and w₂ drops to zero.'),
  ...pair(samples.correlated, 'Correlated features', [0, 0.45, 0.5, 1.5],
    'These features move together. The error curve tilts and the second weight is negative. Compare α = 0 and 0.50.',
    'Try α = 0.45, then 0.50. With these correlated features, w₁ reaches zero first. The fit sits at the bottom corner.'),
]

import samples from '../../../../tests/fixtures/xgboost.json' with { type: 'json' }
import type { Preset } from '../../registry'

const playback = { label: 'Tree iteration' }

export default [
  { name: 'Eight points on a staircase', dataset: samples.steps, camera: 'fit', playback,
    inputDescription: 'Rewind to step 1. The first tree lowers predictions for x below 4 and raises them for x at or above 4.' },
  { name: 'A peak between two valleys', dataset: samples.peak, camera: 'fit', playback,
    inputDescription: 'Select x = 1 and compare steps 1 and 2 at η = 0.5. The overall error drops even as this point moves farther from its target.' },
] satisfies Preset[]

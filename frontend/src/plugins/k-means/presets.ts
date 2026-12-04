import sample from '../../../../tests/fixtures/k-means-2d.json'
import type { Preset } from '../../registry'

export default [{
  name: 'Bộ điểm K-Means 2D',
  dataset: sample.dataset, params: { ...sample.params, trace: 'assignments' }, seed: sample.seed, camera: 'fit',
}] satisfies Preset[]

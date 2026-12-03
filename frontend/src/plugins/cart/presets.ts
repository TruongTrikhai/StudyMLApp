import sample from '../../../../tests/fixtures/cart-2d.json'
import type { Preset } from '../../registry'

export default [{
  name: '12 điểm · 3 lớp',
  dataset: sample.dataset,
  hyperparameters: [{ key: 'max_depth', label: 'Độ sâu tối đa', min: 1, max: 2, step: 1, initial: sample.params.max_depth }],
  camera: 'fit',
}] satisfies Preset[]

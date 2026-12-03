import sample from '../../../../tests/fixtures/cart-2d.json'
import examples from '../../../../tests/fixtures/cart-acceptance.json'
import type { Preset } from '../../registry'

function preset(name: string, { dataset, params }: Pick<typeof sample, 'dataset' | 'params'>): Preset {
  return {
    name, dataset, camera: 'fit',
    hyperparameters: [{ key: 'max_depth', label: 'Độ sâu tối đa', min: 1, max: params.max_depth, step: 1, initial: params.max_depth }],
  }
}

export default [
  preset('12 điểm · 3 lớp', sample),
  preset('16 điểm · Nhiều lần chia', examples.multiSplit),
  preset('6 điểm · Một lớp', examples.singleClass),
]

import sample from '../../../../tests/fixtures/cart-2d.json'
import examples from '../../../../tests/fixtures/cart-acceptance.json'
import type { Preset } from '../../registry'

function preset(name: string, { dataset, params }: Pick<typeof sample, 'dataset' | 'params'>): Preset {
  return {
    name, dataset, camera: 'fit',
    hyperparameters: [{ key: 'max_depth', label: 'Maximum depth', min: 1, max: params.max_depth, step: 1, initial: params.max_depth }],
  }
}

export default [
  preset('12 points · 3 classes', sample),
  preset('16 points · Multiple splits', examples.multiSplit),
  preset('6 points · One class', examples.singleClass),
]

import sample from '../../../../tests/fixtures/mlp-xor.json'
import type { Preset } from '../../registry'

const xor: Preset = {
  name: 'XOR · Record every 10 epochs', dataset: sample.dataset, seed: sample.seed,
  params: sample.params, camera: 'fit',
}
export default [
  xor,
  { ...xor, name: 'XOR · Record every epoch', params: { ...sample.params, record_every: 1 } },
] satisfies Preset[]

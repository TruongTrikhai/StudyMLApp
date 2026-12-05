import sample from '../../../../tests/fixtures/k-means-2d.json'
import emptyCluster from '../../../../tests/fixtures/k-means-empty.json'
import type { Preset } from '../../registry'

function preset(name: string, { dataset, params, seed }: typeof sample): Preset {
  return { name, dataset, params: { ...params, trace: 'assignments' }, seed, camera: 'fit' }
}

export default [
  preset('2D K-Means dataset', sample),
  preset('6 points · Empty cluster C2', emptyCluster),
]

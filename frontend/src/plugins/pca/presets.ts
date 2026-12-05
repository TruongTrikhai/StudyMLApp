import sample from '../../../../tests/fixtures/pca-3d.json'
import volume from '../../../../tests/fixtures/pca-volume.json'
import type { Preset } from '../../registry'

export default [
  { name: '8 points in 3D · One dominant direction', dataset: sample.dataset, camera: 'fit' },
  { name: '8 points in 3D · Spread in three directions', dataset: volume.dataset, camera: 'fit' },
] satisfies Preset[]

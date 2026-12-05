import sample from '../../../../tests/fixtures/pca-3d.json'
import volume from '../../../../tests/fixtures/pca-volume.json'
import type { Preset } from '../../registry'

export default [
  { name: '8 điểm 3D · Một hướng biến thiên chính', dataset: sample.dataset, camera: 'fit' },
  { name: '8 điểm 3D · Phân tán theo ba hướng', dataset: volume.dataset, camera: 'fit' },
] satisfies Preset[]

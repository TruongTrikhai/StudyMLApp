import samples from '../../../../tests/fixtures/dbscan.json' with { type: 'json' }
import type { Preset } from '../../registry'

const playback = { label: 'Cluster expansion' }

export default [
  { name: 'Two groups and an outlier', dataset: samples.groups, camera: 'fit', params: { trace: 'expansion' }, playback,
    inputDescription: 'At ε = 1, inspect P12. Raise ε to 2 to join the two groups and bring P12 into the cluster.' },
  { name: 'A chain of neighbors', dataset: samples.chain, camera: 'fit', params: { trace: 'expansion' }, playback,
    inputDescription: 'At ε = 1, watch P1 change from noise to border. Lower Min samples from 4 to 3 to extend the cluster along the chain.' },
] satisfies Preset[]

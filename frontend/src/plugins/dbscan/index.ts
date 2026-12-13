import type { AlgorithmPlugin } from '../../registry'

export const MAX_EPS = 2.5

export default {
  id: 'dbscan', name: 'DBSCAN',
  engine: 'spatial-manifold', category: 1, subcategory: 'Clustering',
  computeBackend: 'python-live', architectureFidelity: 'verified-open', mvpTier: 'stretch',
  fidelityNote: 'Euclidean DBSCAN with input-order expansion, checked against scikit-learn.',
  maxDatasetPoints: 5000, sliderInteractionMode: 'live-debounced',
  supportsEpochStreaming: true, supportsPlayback: true, playbackStepMs: 800,
  hyperparameters: [
    { key: 'eps', label: 'Epsilon (ε)', min: 0.25, max: MAX_EPS, step: 0.25, initial: 1, quickValues: [0.75, 1, 1.5, 2] },
    { key: 'min_samples', label: 'Min samples', min: 1, max: 8, step: 1, initial: 4 },
  ],
  theoryLoader: () => import('./theory.mdx'),
  sceneComponent: () => import('./DensityScene'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin

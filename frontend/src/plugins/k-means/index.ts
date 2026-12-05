import type { AlgorithmPlugin } from '../../registry'

export const POINT_LIMIT = 5000

export default {
  id: 'k-means', name: 'K-Means',
  engine: 'spatial-manifold', category: 1, subcategory: 'Clustering',
  computeBackend: 'python-live', architectureFidelity: 'verified-open', mvpTier: 'core',
  maxDatasetPoints: POINT_LIMIT, sliderInteractionMode: 'live-debounced',
  supportsEpochStreaming: true, supportsPlayback: true, playbackStepMs: 600, hyperparameters: [],
  theoryLoader: () => import('./theory.mdx'),
  sceneComponent: () => import('./IterationLog'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin

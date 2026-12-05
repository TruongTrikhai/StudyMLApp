import type { AlgorithmPlugin } from '../../registry'

export default {
  id: 'pca', name: 'PCA', engine: 'spatial-manifold', category: 1, subcategory: 'Dimensionality reduction',
  computeBackend: 'python-live', architectureFidelity: 'verified-open', mvpTier: 'core',
  maxDatasetPoints: 5000, sliderInteractionMode: 'commit-on-release',
  supportsEpochStreaming: false, supportsPlayback: false, hyperparameters: [],
  theoryLoader: () => import('./theory.mdx'),
  sceneComponent: () => import('./PcaResults'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin

import type { AlgorithmPlugin } from '../../registry'

export default {
  id: 'cart', name: 'Decision Tree (CART)',
  engine: 'spatial-manifold', category: 1, subcategory: 'Classification tree',
  computeBackend: 'python-live', architectureFidelity: 'verified-open', mvpTier: 'core',
  maxDatasetPoints: 5000, sliderInteractionMode: 'live-debounced',
  supportsEpochStreaming: false, supportsPlayback: false, hyperparameters: [],
  theoryLoader: () => import('./theory.mdx'),
  sceneComponent: () => import('./TreeScene'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin

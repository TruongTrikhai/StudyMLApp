import type { AlgorithmPlugin } from '../../registry'

export default {
  id: 'ridge-lasso', name: 'Ridge / Lasso',
  engine: 'spatial-manifold', category: 1, subcategory: 'Regularized regression',
  computeBackend: 'python-live', architectureFidelity: 'verified-open', mvpTier: 'stretch',
  fidelityNote: 'Two-feature NumPy fits checked against scikit-learn.',
  maxDatasetPoints: 5000, sliderInteractionMode: 'live-debounced',
  supportsEpochStreaming: false, supportsPlayback: false,
  hyperparameters: [],
  theoryLoader: () => import('./theory.mdx'),
  sceneComponent: () => import('./CoefficientScene'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin

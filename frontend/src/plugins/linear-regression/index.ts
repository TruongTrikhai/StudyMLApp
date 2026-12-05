import type { AlgorithmPlugin } from '../../registry'

export default {
  id: 'linear-regression', name: 'Linear / Logistic Regression',
  engine: 'spatial-manifold', category: 1, subcategory: 'Linear regression',
  computeBackend: 'python-live', architectureFidelity: 'verified-open', mvpTier: 'core',
  maxDatasetPoints: 5000, sliderInteractionMode: 'live-debounced',
  supportsEpochStreaming: true, supportsPlayback: true,
  hyperparameters: [
    { key: 'learning_rate', label: 'Learning rate', min: 0.01, max: 0.5, step: 0.01, initial: 0.18 },
    { key: 'epochs', label: 'Training steps', min: 1, max: 120, step: 1, initial: 40 },
  ],
  theoryLoader: () => import('./theory.mdx'),
  sceneAdapter: () => import('./adapter'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin

import type { AlgorithmPlugin } from '../../registry'

export default {
  id: 'xgboost', name: 'XGBoost',
  engine: 'spatial-manifold', category: 1, subcategory: 'Tree ensembles',
  computeBackend: 'python-live', architectureFidelity: 'verified-open', mvpTier: 'stretch',
  fidelityNote: 'XGBoost on CPU with squared error and one depth-one tree per round.',
  maxDatasetPoints: 5000, sliderInteractionMode: 'commit-on-release',
  supportsEpochStreaming: true, supportsPlayback: true, playbackStepMs: 850,
  hyperparameters: [
    { key: 'rounds', label: 'Boosting rounds', min: 1, max: 12, step: 1, initial: 6 },
    { key: 'learning_rate', label: 'Learning rate (η)', min: 0.1, max: 1, step: 0.1, initial: 0.5,
      quickValues: [0.1, 0.3, 0.5, 1] },
  ],
  theoryLoader: () => import('./theory.mdx'),
  sceneComponent: () => import('./BoostScene'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin

import type { AlgorithmPlugin } from '../../registry'

export default {
  id: 'svm', name: 'Support Vector Machine (SVM)',
  engine: 'spatial-manifold', category: 1, subcategory: 'Binary classification',
  computeBackend: 'python-live', architectureFidelity: 'verified-open', mvpTier: 'core',
  maxDatasetPoints: 5000,
  sliderInteractionMode: 'commit-on-release', supportsEpochStreaming: false, supportsPlayback: false,
  hyperparameters: [{ key: 'C', label: 'Penalty C', min: 0.1, max: 20, step: 0.1, initial: 2 }],
  theoryLoader: () => import('./theory.mdx'),
  sceneAdapter: () => import('./adapter'),
  scene3D: () => import('./surface'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin

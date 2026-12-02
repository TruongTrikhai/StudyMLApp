import type { AlgorithmPlugin } from '../../registry'

export default {
  id: 'linear-regression', name: 'Linear / Logistic Regression',
  engine: 'spatial-manifold', category: 1, subcategory: 'Hồi quy tuyến tính',
  computeBackend: 'python-live', architectureFidelity: 'verified-open', mvpTier: 'core',
  maxDatasetPoints: 5000, sliderInteractionMode: 'live-debounced',
  supportsEpochStreaming: true, supportsPlayback: false,
  hyperparameters: [
    { key: 'learning_rate', label: 'Tốc độ học', min: 0.01, max: 0.5, step: 0.01, initial: 0.18 },
    { key: 'epochs', label: 'Số bước học', min: 1, max: 120, step: 1, initial: 40 },
  ],
  theoryLoader: () => import('./theory.mdx'),
  sceneAdapter: () => import('./adapter'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin

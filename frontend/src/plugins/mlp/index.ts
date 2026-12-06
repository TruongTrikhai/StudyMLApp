import type { AlgorithmPlugin } from '../../registry'

export default {
  id: 'mlp', name: 'Multilayer Perceptron (MLP)',
  engine: 'neural-tensor', category: 2, subcategory: 'Feedforward networks',
  computeBackend: 'python-live', architectureFidelity: 'verified-open', mvpTier: 'core',
  fidelityNote: 'PyTorch Linear → Tanh → Linear, trained with full-batch Adam.',
  maxDatasetPoints: 1024, sliderInteractionMode: 'live-debounced',
  supportsEpochStreaming: true, supportsPlayback: true, playbackStepMs: 320,
  hyperparameters: [],
  theoryLoader: () => import('./theory.mdx'),
  sceneComponent: () => import('./MlpTraining'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin

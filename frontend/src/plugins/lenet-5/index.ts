import type { AlgorithmPlugin } from '../../registry'

export default {
  id: 'lenet-5', name: 'LeNet-5', engine: 'neural-tensor', category: 2,
  subcategory: 'Convolutional networks', computeBackend: 'python-live',
  architectureFidelity: 'verified-open', mvpTier: 'core',
  fidelityNote: 'PyTorch tutorial variant with ReLU, max pooling, and reproducible untrained weights.',
  sliderInteractionMode: 'live-debounced', supportsEpochStreaming: false, supportsPlayback: true, playbackStepMs: 650,
  hyperparameters: [],
  theoryLoader: () => import('./theory.mdx'),
  sceneComponent: () => import('./LeNetForward'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin

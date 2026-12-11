import type { AlgorithmPlugin } from '../../registry'

export default {
  id: 'vanilla-transformer', name: 'Vanilla Transformer', engine: 'sequence-attention', category: 4,
  subcategory: 'Encoder–decoder networks', computeBackend: 'python-tiny', architectureFidelity: 'verified-open',
  fidelityNote: 'PyTorch encoder and decoder layers with sinusoidal positions and seeded, untrained weights.',
  mvpTier: 'core', sliderInteractionMode: 'live-debounced', supportsEpochStreaming: false, supportsPlayback: true, playbackStepMs: 650,
  hyperparameters: [],
  theoryLoader: () => import('./theory.mdx'),
  sceneComponent: () => import('./TransformerForward'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin

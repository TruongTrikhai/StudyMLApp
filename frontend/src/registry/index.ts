import type { ComponentType } from 'react'
import type { decodeFrame } from '../core/protocol/protocol'
import type { engines } from './engines'

export type Frame = ReturnType<typeof decodeFrame>
export type Hyperparameter = { key: string; label: string; min: number; max: number; step: number; initial: number }
export interface Preset {
  name: string
  dataset: number[][]
  camera: 'fit'
  params?: Record<string, string | number>
  hyperparameters?: Hyperparameter[]
  legend?: { mark: 'point' | 'line' | 'dashed' | 'class-zero' | 'class-one'; label: string }[]
}
export type Metric = { label: string; value: string }
export type SceneAdapter = (canvas: HTMLCanvasElement, preset: Preset) => {
  apply(frame: Frame): Metric[]
  dispose(): void
}
export interface AlgorithmPlugin {
  id: string
  name: string
  category: 1 | 2 | 3 | 4 | 5 | 6
  subcategory: string
  engine: typeof engines[number]
  computeBackend: 'python-live' | 'python-tiny' | 'ts-worker' | 'static-telemetry'
  architectureFidelity: 'verified-open' | 'verified-paper' | 'conceptual-inferred'
  fidelityNote?: string
  mvpTier: 'core' | 'stretch' | 'post-mvp'
  maxDatasetPoints?: number
  sliderInteractionMode: 'live-debounced' | 'commit-on-release'
  estimatedComputeNote?: string
  supportsEpochStreaming: boolean
  supportsPlayback: boolean
  hyperparameters: Hyperparameter[]
  theoryLoader: () => Promise<{ default: ComponentType }>
  sceneAdapter: () => Promise<{ default: SceneAdapter }>
  presetsLoader: () => Promise<{ default: Preset[] }>
}

const metadata = import.meta.glob<AlgorithmPlugin>('../plugins/*/index.ts', { eager: true, import: 'default' })
export const plugins = Object.values(metadata).sort((a, b) => a.name.localeCompare(b.name))

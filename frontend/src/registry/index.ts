import type { ComponentType, PropsWithChildren } from 'react'
import type { decodeFrame } from '../core/protocol/protocol'
import type { engines } from './engines'
import type { SceneTarget } from '../core/lesson/targets'

export type Frame = ReturnType<typeof decodeFrame>
export type Hyperparameter = {
  key: string; label: string; min: number; max: number; step: number; initial: number
  quickValues?: number[]
}
export interface Preset {
  name: string
  dataset: number[][]
  camera: 'fit'
  seed?: number
  playback?: false | { label: string }
  params?: Record<string, string | number>
  hyperparameters?: Hyperparameter[]
  maxDatasetPoints?: number
  inputDescription?: string
  legend?: { mark: 'point' | 'line' | 'dashed' | 'class-zero' | 'class-one' | 'support'; label: string }[]
}
export type Metric = { label: string; value: string }
export interface LessonProps { preset: Preset; step: number | null; finalEpoch: boolean }
export interface SceneProps {
  frame: Frame | null
  preset: Preset
  playbackStepMs?: number
  onEditPreset?: (preset: Preset) => void
  target?: SceneTarget | null
  onSelectTarget?: (target: SceneTarget | null) => void
}
export type SceneProvider = ComponentType<PropsWithChildren<SceneProps>>
export type ModelControls = ComponentType<{ onValidityChange: (valid: boolean) => void }>
export type SceneAdapter = (canvas: HTMLCanvasElement, preset: Preset) => {
  apply(frame: Frame): Metric[]
  highlight?(target: SceneTarget | null): void
  readonly visibleTargets?: SceneTarget[]
  dispose(): void
}
interface AlgorithmMetadata {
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
  playbackStepMs?: number
  hyperparameters: Hyperparameter[]
  theoryLoader: () => Promise<{ default: ComponentType<LessonProps> }>
  presetsLoader: () => Promise<{ default: Preset[] }>
}

type CanvasLoader = () => Promise<{ default: SceneAdapter }>
export type AlgorithmPlugin = AlgorithmMetadata & (
  | { sceneAdapter: CanvasLoader; scene3D?: CanvasLoader; sceneComponent?: never }
  | { sceneComponent: () => Promise<{ default: ComponentType<SceneProps>; Provider?: SceneProvider; Controls?: ModelControls }>; sceneAdapter?: never; scene3D?: never }
)

const metadata = import.meta.glob<AlgorithmPlugin>('../plugins/*/index.ts', { eager: true, import: 'default' })
export const plugins = Object.values(metadata).sort((a, b) => a.name.localeCompare(b.name))

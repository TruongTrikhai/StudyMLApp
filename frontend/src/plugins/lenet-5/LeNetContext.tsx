import { createContext, useContext, useMemo, useState, type PropsWithChildren } from 'react'
import type { DecodedTensor } from '../../core/protocol/protocol'
import type { Frame, SceneProps } from '../../registry'
import { readConvolution, type Convolution } from './convolution'
import type { LeNetPreset } from './presets'

export const architecture: [string, string, number[]][] = [
  ['input', 'Normalized image', [1, 1, 32, 32]],
  ['conv1', '5 × 5 convolution', [1, 6, 28, 28]],
  ['relu1', 'ReLU', [1, 6, 28, 28]],
  ['pool1', '2 × 2 max pool', [1, 6, 14, 14]],
  ['conv2', '5 × 5 convolution', [1, 16, 10, 10]],
  ['relu2', 'ReLU', [1, 16, 10, 10]],
  ['pool2', '2 × 2 max pool', [1, 16, 5, 5]],
  ['flatten', 'Flatten', [1, 400]],
  ['fc1', 'Linear', [1, 120]], ['relu3', 'ReLU', [1, 120]],
  ['fc2', 'Linear', [1, 84]], ['relu4', 'ReLU', [1, 84]],
  ['output', 'Linear', [1, 10]],
]

function readPass(frame: Frame) {
  const metadata = frame.tensors.find(t => t.tensorId === 0)
  if (metadata?.dtype !== 'u8') return null
  try {
    const info = JSON.parse(new TextDecoder().decode(metadata.values))
    if (typeof info?.device !== 'string' || !Array.isArray(info.layers)
      || !info.layers.every((l: LayerReport) => l && typeof l.name === 'string' && Array.isArray(l.shape)
        && l.shape.length > 0 && l.shape.every(n => Number.isInteger(n) && n > 0))) return null
    const logits = frame.tensors.find(t => t.tensorId === info.logits_id)
    if (logits?.dtype !== 'f32' || logits.shape.join(',') !== '1,10' || !logits.values.every(Number.isFinite)) return null
    const layers: LayerReport[] = info.layers
    return { device: info.device as string, layers, logits: logits.values, maps: readFeatureMaps(layers, frame, info.convolutions) }
  } catch { return null }
}

type LayerReport = { name: string; shape: number[]; tensor_id?: number; center_values?: number[] }
type FeatureMap = {
  name: string
  tensor: Omit<DecodedTensor, 'values' | 'minmax'> & { values: Uint8Array; minmax: [number, number] }
  centers: number[]
  convolution?: Convolution
}
export type SelectedCell = { map: FeatureMap; row: number; col: number; index: number; value: number }

function readFeatureMaps(layers: LayerReport[], frame: Frame, convolutions?: Record<string, Record<string, number>>): FeatureMap[] {
  if (frame.tensors.length === 2 && layers.every(l => l.tensor_id === undefined && l.center_values === undefined)) return []
  const maps: FeatureMap[] = []
  for (const layer of layers.slice(1).filter(l => l.shape.length === 4)) {
    const tensor = frame.tensors.find(t => t.tensorId === layer.tensor_id)
    if (tensor?.dtype !== 'u8' || !tensor.minmax || !(tensor.values instanceof Uint8Array)
      || layer.shape[0] !== 1 || tensor.shape.join(',') !== layer.shape.join(',')
      || !Array.isArray(layer.center_values) || layer.center_values.length !== layer.shape[1]
      || !layer.center_values.every(Number.isFinite) || maps.some(m => m.tensor.tensorId === tensor.tensorId)) {
      throw new Error('Invalid LeNet feature map.')
    }
    // Drop the singleton batch axis; channel, row and column still address the wire bytes directly.
    const [, channels, height, width] = tensor.shape
    const convolution = convolutions && (layer.name === 'conv1' || layer.name === 'conv2')
      ? readConvolution(frame, convolutions[layer.name], layer.name === 'conv1' ? 1 : 6, channels, height, width) : undefined
    maps.push({ name: layer.name, centers: layer.center_values, convolution,
      tensor: { ...tensor, shape: tensor.shape.slice(1), values: tensor.values, minmax: tensor.minmax } })
  }
  return maps
}

// The six convolution, activation and pooling outputs occur consecutively after the input.
export const spatialLayers = architecture.slice(1, 7)

function useModel({ frame, preset: runPreset }: { frame: Frame | null; preset: LeNetPreset }) {
  const images = runPreset.images ?? [runPreset]
  const image = images[frame?.stepId ?? 0]
  const pass = useMemo(() => frame && image ? readPass(frame) : null, [frame, image])
  const preset = image ?? images[0]
  const [layerIndex, setLayerIndex] = useState(0)
  const [channel, setChannel] = useState(0)
  const [position, setPosition] = useState<[number, number] | null>(null)
  const [name, operation, shape] = spatialLayers[layerIndex]
  const [sourceName, , inputShape] = architecture[layerIndex]
  const map = pass?.maps.find(item => item.name === name)
  let cell: SelectedCell | undefined
  if (map) {
    const [, height, width] = map.tensor.shape
    const [row, col] = (map.convolution && position) ?? [Math.floor(height / 2), Math.floor(width / 2)]
    const index = (channel * height + row) * width + col
    cell = { map, row, col, index, value: map.convolution?.preactivation[index] ?? map.centers[channel] }
  }
  function selectLayer(next: number) {
    if (next === layerIndex) return
    setLayerIndex(next)
    setChannel(0)
    setPosition(null)
  }
  return { pass, preset, imageName: preset.name.split(' · ')[0], layerIndex, selectLayer, name, operation, shape, sourceName, inputShape, cell,
    channel, setChannel, setPosition }
}

const Context = createContext<ReturnType<typeof useModel> | null>(null)
export function Provider({ children, ...props }: PropsWithChildren<SceneProps>) {
  const model = useModel(props)
  return <Context.Provider value={model}>{children}</Context.Provider>
}

export function useLeNet() {
  const model = useContext(Context)
  if (!model) throw new Error('The LeNet lesson requires the current forward pass.')
  return model
}

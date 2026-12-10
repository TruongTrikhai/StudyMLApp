import { useMemo, useState } from 'react'
import { TensorHeatmap } from '../../ActivationHeatmap'
import type { DecodedTensor } from '../../core/protocol/protocol'
import type { Frame } from '../../registry'
import { readConvolution, type Convolution } from './convolution'
import InputImage from './InputImage'
import KernelInspector from './KernelInspector'

export type LayerReport = { name: string; shape: number[]; tensor_id?: number; center_values?: number[] }
type FeatureMap = {
  name: string
  tensor: Omit<DecodedTensor, 'values' | 'minmax'> & { values: Uint8Array; minmax: [number, number] }
  centers: number[]
  convolution?: Convolution
}

export function readFeatureMaps(layers: LayerReport[], frame: Frame, convolutions?: Record<string, Record<string, number>>): FeatureMap[] {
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

const format = (value: number) => Number(value.toPrecision(8)).toString()

export default function FeatureMaps({ maps, rows }: { maps: FeatureMap[]; rows: number[][] }) {
  const [layer, setLayer] = useState(0)
  const [channel, setChannel] = useState(0)
  const [position, setPosition] = useState<[number, number] | null>(null)
  const { name, tensor, centers, convolution } = maps[layer]
  const [channels, height, width] = tensor.shape
  const [low, high] = tensor.minmax
  const [minCode, maxCode] = useMemo(() => {
    let min = 255, max = 0
    for (const code of tensor.values) {
      min = Math.min(min, code)
      max = Math.max(max, code)
    }
    return [min, max]
  }, [tensor.values])
  const [row, col] = position ?? [Math.floor(height / 2), Math.floor(width / 2)]
  const index = (channel * height + row) * width + col
  const code = tensor.values[index]
  const decode = (byte: number) => low + (byte / 255) * (high - low)
  const sample = decode(code)
  const exact = convolution?.preactivation[index] ?? centers[channel]
  const error = Math.abs(sample - exact)
  const bound = (high - low) / 510

  return <>
    {!convolution && <InputImage rows={rows} />}
    <figure className="activation-heatmap lenet-maps" aria-label="Feature maps">
    <figcaption>Feature maps</figcaption>
    <div className="heatmap-controls">
      <label>Feature layer <select value={layer} onChange={e => { setLayer(Number(e.target.value)); setChannel(0); setPosition(null) }}>
        {maps.map((m, i) => <option key={m.tensor.tensorId} value={i}>{m.name}</option>)}
      </select></label>
      <label>Channel <select value={channel} onChange={e => setChannel(Number(e.target.value))}>
        {Array.from({ length: channels }, (_, i) => <option key={i} value={i}>{i}</option>)}
      </select></label>
    </div>
    {convolution && <div className="kernel-position">
      <label>Output row · {row}<input type="range" aria-label="Output row" min={0} max={height - 1} value={row}
        onChange={e => setPosition([e.target.valueAsNumber, col])} /></label>
      <label>Output column · {col}<input type="range" aria-label="Output column" min={0} max={width - 1} value={col}
        onChange={e => setPosition([row, e.target.valueAsNumber])} /></label>
    </div>}
    <TensorHeatmap activation={tensor} name={name} channel={channel} range={tensor.minmax} scale="Layer" markedCell={[row, col]}
      onPickCell={convolution && ((r, c) => setPosition([r, c]))} />
    <table aria-label="Feature map values">
      <caption>8-bit decoding check</caption>
      <thead><tr><th>Value</th><th>PyTorch</th><th>Decoded</th></tr></thead>
      <tbody>
        <tr><th scope="row">Layer minimum</th><td>{format(low)}</td><td>{format(decode(minCode))}</td></tr>
        <tr><th scope="row">Layer maximum</th><td>{format(high)}</td><td>{format(decode(maxCode))}</td></tr>
        <tr><th scope="row">Outlined cell <small>Channel {channel}, row {row}, column {col}</small></th>
          <td>{format(exact)}</td><td>{format(sample)}</td></tr>
      </tbody>
    </table>
    <p>Cell error <output aria-label="Cell error">{format(error)}</output> · Half-step bound <output aria-label="Half-step bound">{format(bound)}</output></p>
    </figure>
    {convolution && <KernelInspector key={name} conv={convolution} name={name} channel={channel} row={row} col={col} rows={rows} />}
  </>
}

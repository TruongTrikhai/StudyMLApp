import { useMemo } from 'react'
import { TensorHeatmap } from '../../ActivationHeatmap'
import { spatialLayers, useLeNet, type SelectedCell } from './LeNetContext'
import InputImage from './InputImage'
import KernelInspector from './KernelInspector'

const format = (value: number) => Number(value.toPrecision(8)).toString()

export default function FeatureMaps({ cell }: { cell: SelectedCell }) {
  const { layerIndex, selectLayer, channel, setChannel, setPosition } = useLeNet()
  const { map, row, col, index, value: exact } = cell
  const { name, tensor, convolution } = map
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
  const code = tensor.values[index]
  const decode = (byte: number) => low + (byte / 255) * (high - low)
  const sample = decode(code)
  const error = Math.abs(sample - exact)
  const bound = (high - low) / 510

  return <>
    {!convolution && <InputImage />}
    <figure className="activation-heatmap lenet-maps" aria-label="Feature maps">
    <figcaption>Feature maps</figcaption>
    <div className="heatmap-controls">
      <label>Feature layer <select value={layerIndex} onChange={e => selectLayer(Number(e.target.value))}>
        {spatialLayers.map(([layerName], i) => <option key={layerName} value={i}>{layerName}</option>)}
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
    {convolution && <KernelInspector key={name} conv={convolution} name={name} channel={channel} row={row} col={col} />}
  </>
}

import { useMemo } from 'react'
import type { Frame, SceneProps } from '../../registry'
import FeatureMaps, { readFeatureMaps, type LayerReport } from './FeatureMaps'
import InputImage from './InputImage'
import './forward.css'

const architecture: [string, string, number[]][] = [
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

export default function LeNetForward({ frame, preset }: SceneProps) {
  const pass = useMemo(() => frame && readPass(frame), [frame])
  const matches = architecture.map(([name, , shape], i) => {
    const actual = pass?.layers[i]
    return actual?.name === name && actual.shape.join(',') === shape.join(',')
  })
  const allMatch = pass?.layers.length === architecture.length && matches.every(Boolean)
  return <div className="lenet-forward">
    {!pass?.maps.length && <InputImage rows={preset.dataset} />}
    {!frame && <p>Run the model to measure each layer. Shapes include the batch dimension.</p>}
    {frame && !pass && <p role="alert">The LeNet forward-pass result is incomplete.</p>}
    {pass && <p role={allMatch ? 'status' : 'alert'}>{allMatch
      ? `All ${architecture.length} shapes match, including the input.` : 'The observed layer sequence differs from the expected architecture.'} Device · {pass.device}</p>}
    {pass && pass.maps.length > 0 && <FeatureMaps key={frame?.sessionId} maps={pass.maps} rows={preset.dataset} />}
    <table aria-label="LeNet layer shapes">
      <caption>Layer shapes</caption>
      <thead><tr><th>Layer</th><th>Expected</th><th>Observed</th></tr></thead>
      <tbody>{architecture.map(([name, operation, shape], i) => {
        const actual = pass?.layers[i]
        return <tr key={name}>
          <th scope="row">{name}<small>{operation}</small></th><td>{shape.join(' × ')}</td>
          <td>{actual ? <>{actual.name !== name && actual.name + ' · '}{actual.shape.join(' × ')}</> : '—'}</td>
        </tr>
      })}</tbody>
    </table>
    {pass && <details><summary>Output logits · 10 digits</summary>
      <p>These scores come from untrained weights initialized with seed {preset.seed}.</p>
      <dl className="lenet-logits">{Array.from(pass.logits, (value, i) =>
        <div key={i}><dt>Digit {i}</dt><dd>{value.toFixed(5)}</dd></div>)}</dl>
    </details>}
  </div>
}

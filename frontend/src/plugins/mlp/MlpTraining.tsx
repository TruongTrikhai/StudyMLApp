import { useMemo } from 'react'
import ActivationHeatmap from '../../ActivationHeatmap'
import type { Frame, SceneProps } from '../../registry'
import LayerSpace from './LayerSpace'
import './training.css'

const layerNames = ['hidden', 'tanh', 'output']

function readCheckpoint(frame: Frame, samples: number) {
  const trace = frame.tensors.find(t => t.tensorId === 0)
  if (!(trace?.values instanceof Float32Array) || trace.shape.length !== 2
    || trace.shape[0] !== frame.stepId + 1 || trace.shape[1] !== 2) return null
  const layers = []
  for (const [i, name] of layerNames.entries()) {
    const activation = frame.tensors.find(t => t.tensorId === i + 1)
    if (activation?.dtype !== 'f32' || activation.shape.length !== 2
      || activation.shape[0] !== samples || activation.shape[1] !== (i === 2 ? 1 : 4)) return null
    layers.push({ name, call: 1, activation })
  }
  // Older checkpoints contain only the loss trace and the three captured layers.
  if (frame.tensors.length === 4) return { history: trace.values, layers, geometry: null }
  const matrix = (id: number, rows: number, cols: number) => frame.tensors.find(t =>
    t.tensorId === id && t.dtype === 'f32' && t.shape.length === 2 && t.shape[0] === rows && t.shape[1] === cols)
  const inputs = matrix(4, samples, 2)
  const hidden = matrix(5, 4, 3)?.values, output = matrix(6, 1, 5)?.values
  if (!inputs || !(hidden instanceof Float32Array) || !(output instanceof Float32Array)) return null
  layers.push({ name: 'input', call: 1, activation: inputs })
  return { history: trace.values, layers, geometry: { inputs, hidden, output } }
}

function LossPlot({ history, epochs }: { history: Float32Array; epochs: number }) {
  const width = 280, height = 128, left = 45, right = width - 10, top = 12, bottom = height - 24
  const maxLoss = Math.max(...history.filter((_, i) => i % 2 === 1))
  const x = (epoch: number) => left + (right - left) * epoch / epochs
  const y = (loss: number) => bottom - (bottom - top) * loss / (maxLoss || 1)
  const points = []
  for (let i = 0; i < history.length; i += 2) points.push(x(history[i]) + ',' + y(history[i + 1]))
  return <figure className="mlp-loss">
    <figcaption>Training loss</figcaption>
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Binary cross-entropy by epoch">
      <path d={`M${left} ${top} V${bottom} H${right}`} fill="none" stroke="#99aca5" />
      <g fill="#42574d" fontSize="10">
        <text x={left - 5} y={top + 4} textAnchor="end">{maxLoss.toFixed(3)}</text>
        <text x={left - 5} y={bottom} textAnchor="end">0</text>
        <text x={left} y={bottom + 15}>0</text><text x={right} y={bottom + 15} textAnchor="end">{epochs}</text>
        <text x={(left + right) / 2} y={bottom + 15} textAnchor="middle">Epoch</text>
      </g>
      <polyline points={points.join(' ')} fill="none" stroke="#08795a" strokeWidth="2" />
      <circle cx={x(history[history.length - 2])} cy={y(history[history.length - 1])} r="3" fill="#173e39" />
    </svg>
  </figure>
}

export default function MlpTraining({ frame, preset }: SceneProps) {
  const checkpoint = useMemo(() => frame && readCheckpoint(frame, preset.dataset.length), [frame, preset.dataset.length])
  if (!frame) return <p>Run the model to see its loss and layer activations.</p>
  if (!checkpoint) return <p role="alert">Invalid MLP checkpoint.</p>
  const { history, layers, geometry } = checkpoint
  const logits = layers[2].activation.values
  const correct = preset.dataset.filter((point, i) => Number(logits[i] >= 0) === point[2]).length
  return <section className="mlp-training" aria-label="MLP training checkpoint">
    <dl className="metrics">
      <div><dt>Epoch</dt><dd>{history[history.length - 2]}</dd></div>
      <div><dt>Binary cross-entropy</dt><dd>{history[history.length - 1].toFixed(5)}</dd></div>
      <div><dt>Correct predictions</dt><dd>{correct}/{preset.dataset.length}</dd></div>
    </dl>
    {geometry && <LayerSpace geometry={geometry} layers={layers} dataset={preset.dataset} />}
    <LossPlot history={history} epochs={Number(preset.params?.epochs)} />
    {!geometry && <ActivationHeatmap layers={layers} />}
  </section>
}

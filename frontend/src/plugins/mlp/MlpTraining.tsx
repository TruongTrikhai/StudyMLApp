import ActivationHeatmap from '../../ActivationHeatmap'
import type { SceneProps } from '../../registry'
import { useMlp } from './MlpContext'
import LayerSpace from './LayerSpace'
import './training.css'

export { Provider } from './MlpContext'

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
  const { checkpoint } = useMlp()
  if (!frame) return <p>Run the model to see its loss and layer activations.</p>
  if (!checkpoint) return <p role="alert">Invalid MLP checkpoint.</p>
  const { history, layers, geometry } = checkpoint
  const logits = layers[2].activation.values
  const correct = preset.dataset.filter((point, i) => Number(logits[i] >= 0) === point[2]).length
  return <section className="mlp-training" aria-label="MLP training checkpoint">
    <dl className="metrics">
      <div><dt>Epoch</dt><dd>{checkpoint.epoch}</dd></div>
      <div><dt>Binary cross-entropy</dt><dd>{history[history.length - 1].toFixed(5)}</dd></div>
      <div><dt>Correct predictions</dt><dd>{correct}/{preset.dataset.length}</dd></div>
    </dl>
    {geometry && <LayerSpace geometry={geometry} layers={layers} dataset={preset.dataset} />}
    <LossPlot history={history} epochs={Number(preset.params?.epochs)} />
    {!geometry && <ActivationHeatmap layers={layers} />}
  </section>
}

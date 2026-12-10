import type { SceneProps } from '../../registry'
import FeatureMaps from './FeatureMaps'
import InputImage from './InputImage'
import { architecture, spatialLayers, useLeNet } from './LeNetContext'
import './forward.css'

export { Provider } from './LeNetContext'

export default function LeNetForward({ frame }: SceneProps) {
  const { pass, cell, layerIndex, selectLayer, preset } = useLeNet()
  const matches = architecture.map(([name, , shape], i) => {
    const actual = pass?.layers[i]
    return actual?.name === name && actual.shape.join(',') === shape.join(',')
  })
  const allMatch = pass?.layers.length === architecture.length && matches.every(Boolean)
  return <div className="lenet-forward">
    {!cell && <InputImage />}
    {!frame && <p>Run the model to measure each layer. Shapes include the batch dimension.</p>}
    {frame && !pass && <p role="alert">The LeNet forward-pass result is incomplete.</p>}
    {pass && <p role={allMatch ? 'status' : 'alert'}>{allMatch
      ? `All ${architecture.length} shapes match, including the input.` : 'The observed layer sequence differs from the expected architecture.'} Device · {pass.device}</p>}
    {cell && <FeatureMaps key={frame?.sessionId} cell={cell} />}
    <table aria-label="LeNet layer shapes">
      <caption>Layer shapes</caption>
      <thead><tr><th>Layer</th><th>Expected</th><th>Observed</th></tr></thead>
      <tbody>{architecture.map(([name, operation, shape], i) => {
        const actual = pass?.layers[i]
        const spatial = spatialLayers.findIndex(([layerName]) => layerName === name)
        return <tr key={name} className={spatial === layerIndex ? 'lenet-current-row' : undefined}>
          <th scope="row">{spatial >= 0
            ? <button type="button" className="lenet-layer-choice" aria-pressed={spatial === layerIndex}
              onClick={() => selectLayer(spatial)}>{name}</button>
            : name}<small>{operation}</small></th><td>{shape.join(' × ')}</td>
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

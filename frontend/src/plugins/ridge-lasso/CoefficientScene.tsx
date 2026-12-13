import type { SceneProps } from '../../registry'
import { format, type readFit } from './adapter'
import ConstraintPlot from './ConstraintPlot'
import { useFit } from './FitLesson'
import './coefficients.css'

export { Provider } from './FitLesson'

function explainFit({ weights, alpha }: ReturnType<typeof readFit>) {
  if (alpha === 0) return 'Both markers coincide at the least-squares fit. The penalty is off.'
  if (!weights[0] && !weights[1]) return 'The region has collapsed to the origin. Only the intercept remains.'
  if (!weights[1]) return 'The fit lies on the horizontal axis. Changing x₂ alone has no effect on the prediction.'
  if (!weights[0]) return 'The fit lies on the vertical axis. Changing x₁ alone has no effect on the prediction.'
  return 'The green point is the pair of weights with the smallest error inside the shaded region.'
}

export default function CoefficientScene({ frame, preset, target, onSelectTarget }: SceneProps) {
  const model = preset.params?.mode === 'lasso' ? 'Lasso' : 'Ridge'
  const data = preset.dataset
  const fit = useFit()
  if (frame && !fit) return <p role="alert">Could not read the regression result. Run the model again.</p>
  const scale = fit && Math.max(...fit.weights.map(Math.abs), ...fit.baseline.map(Math.abs)) || 1

  return <div className="regularized-fit">
    <div className={fit ? 'fit-overview' : undefined}>
      {fit && <ConstraintPlot fit={fit} preset={preset} target={target} onSelectTarget={onSelectTarget} />}
      <div className="weight-chart">
        <h3>{model} coefficients {fit && <span>α = {format(fit.alpha)}</span>}</h3>
        {fit ? <>
          <div className="weight-key"><span>Least squares</span><span>{model}</span></div>
          {['w₁', 'w₂'].map((label, index) => <div className="weight-pair" key={label}>
            <strong>{label}</strong>
            {[fit.baseline[index], fit.weights[index]].map((value, row) => <div className="weight-bar" key={row}>
              <i aria-hidden="true" style={{ width: (100 * Math.abs(value) / scale) + '%' }} />
              <span aria-label={(row ? model : 'Least squares') + ' ' + label}>{format(value)}</span>
            </div>)}
          </div>)}
          <small>Bar length shows the absolute value of each coefficient.</small>
          <dl className="metrics">
            <div><dt>Intercept b</dt><dd>{format(fit.intercept)}</dd></div>
            <div><dt>Mean squared error</dt><dd>{format(fit.mse)}</dd></div>
          </dl>
          <p>{explainFit(fit)}</p>
        </> : <p>Run the model or move the penalty slider to compare both weights with least squares.</p>}
      </div>
    </div>
    <table>
      <caption>Observations and predictions</caption>
      <thead><tr><th>x₁</th><th>x₂</th><th>Actual y</th><th>Predicted ŷ</th></tr></thead>
      <tbody>{data.map(([x1, x2, y], i) => <tr key={i}>
        <td>{x1}</td><td>{x2}</td><td>{y}</td>
        <td>{fit ? format(fit.predictions[i]) : '—'}</td>
      </tr>)}</tbody>
    </table>
  </div>
}

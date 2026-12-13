import type { SceneProps } from '../../registry'
import { featurePlane, PlaneAxes } from '../../core/scene/FeaturePlane'
import { targetColors } from '../../core/lesson/targets'
import { fmt, predictionPath, signed } from './adapter'
import { useBoost } from './BoostLesson'
import './boost.css'

export { Provider } from './BoostLesson'

function FitPlot({ target }: Pick<SceneProps, 'target'>) {
  const { data, step, selected, select, leaf, leaves } = useBoost()
  const highlight = target === 'boostResidual'
  const xs = data.map(([x]) => x), ys = data.map(([, y]) => y)
  if (step) ys.push(...step.previous, ...step.prediction)
  const padX = Math.max(0.5, (Math.max(...xs) - Math.min(...xs)) * 0.06)
  const padY = Math.max(1, (Math.max(...ys) - Math.min(...ys)) * 0.12)
  const plane = featurePlane({
    xmin: Math.min(...xs) - padX, xmax: Math.max(...xs) + padX,
    ymin: Math.min(...ys) - padY, ymax: Math.max(...ys) + padY,
  }, 440)
  const { px, py, top, bottom } = plane
  const cut = step?.split == null ? null : px(step.split)
  const start = cut !== null && leaf === leaves[1] ? cut : plane.left
  const end = cut !== null && leaf === leaves[0] ? cut : plane.right
  return <svg className="boost-plot" viewBox={plane.viewBox} role="group" aria-label="Predictions and targets">
    {leaf && <rect className="boost-region" x={start} y={top} width={end - start} height={bottom - top}
      fill={targetColors.boostLeaf} fillOpacity={target === 'boostLeaf' ? .17 : .055} />}
    <PlaneAxes plane={plane} grid xLabel="x" yLabel="y" />
    {cut !== null && <line className="boost-cut" x1={cut} x2={cut} y1={top} y2={bottom}
      stroke="#527661" strokeDasharray="2 4" />}
    {step && <>
      {step.round > 0 && <path className="boost-previous" d={predictionPath(data, step.previous, plane)} />}
      <path className="boost-fit" d={predictionPath(data, step.prediction, plane)} />
      <g className="boost-errors" stroke={targetColors.boostResidual}
        strokeWidth={highlight ? 3 : 1.6} strokeDasharray={highlight ? undefined : '3 2'}>
        {data.map(([x, y], i) => <line key={i} x1={px(x)} x2={px(x)} y1={py(y)} y2={py(step.prediction[i])} />)}
      </g>
    </>}
    {data.map(([x, y], i) => {
      const label = 'Point ' + (i + 1) + ' · x = ' + x + ' · y = ' + y
      return <g key={i} role="button" tabIndex={0} className="boost-point" transform={'translate(' + px(x) + ',0)'}
        aria-pressed={i === selected} aria-label={label} onClick={() => select(i)}
        onKeyDown={event => {
          if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); select(i) }
        }}>
        <title>{label}</title>
        <rect x="-11" y={top} width="22" height={bottom - top} rx="5" />
        {step && leaf && target === 'boostLeaf' && leaves[step.leafIndex(x)] === leaf &&
          <circle className="boost-member" cy={py(step.prediction[i])} r="8.5" fill="none" stroke={targetColors.boostLeaf} />}
        {step && <circle cy={py(step.prediction[i])} r="3.4" fill="#087256" stroke="white" />}
        <circle cy={py(y)} r="5.2" fill={step ? 'none' : 'white'} stroke="#244b78" strokeWidth="2.2" />
      </g>
    })}
  </svg>
}

function TreeRule({ target, onSelectTarget }: Pick<SceneProps, 'target' | 'onSelectTarget'>) {
  const { step, leaves, leaf, select } = useBoost()
  if (!step) return <p className="boost-mean">Select a point, then run the model to track its prediction.</p>
  if (!step.round) return <p className="boost-mean">Start with the target mean of <b>{fmt(step.prediction[0])}</b> for every point.</p>
  return <div className="boost-tree" role="group" aria-label="Current tree contributions">
    <div className="boost-root">{step.split === null ? 'One leaf' : 'Split at x = ' + fmt(step.split)}</div>
    <div className="boost-rule" data-split={step.split !== null}>
      {leaves.map(group => <button type="button" key={group.rule} data-active={group === leaf}
        aria-label={'Inspect leaf ' + group.rule} aria-pressed={group === leaf && target === 'boostLeaf'}
        disabled={!group.members.length}
        onClick={() => {
          if (group !== leaf) select(group.members[0])
          onSelectTarget?.(group === leaf && target === 'boostLeaf' ? null : 'boostLeaf')
        }}>
        <span>{group.rule}</span><b>{signed(group.change)}</b>
        <small>{group.members.length} {group.members.length === 1 ? 'point' : 'points'}</small>
      </button>)}
    </div>
  </div>
}

export default function BoostScene({ frame, target, onSelectTarget }: SceneProps) {
  const { data, step, selected, select, x } = useBoost()
  if (frame && !step) return <p role="alert">Invalid XGBoost result. Run the model again.</p>
  const highlight = target === 'boostResidual'
  return <div className="boost-scene">
    <header>
      <h3>{!step ? 'Regression targets' : step.round ? 'Tree ' + step.round + ' of ' + step.rounds : 'Starting prediction'}</h3>
      {step && <span>η = {fmt(step.rate)} · Training RMSE <b>{fmt(step.rmse)}</b></span>}
    </header>
    <FitPlot target={target} />
    <div className="boost-key">
      <span>○ Target</span><span>━ Prediction</span><span>┄ Previous</span><span>┆ Residual</span>
    </div>
    <TreeRule target={target} onSelectTarget={onSelectTarget} />
    <div className="boost-inspect">
      <label>Inspect point
        <select value={selected} onChange={e => select(Number(e.target.value))}>
          {data.map(([a, b], i) => <option key={i} value={i}>P{i + 1} (x = {a}, y = {b})</option>)}
        </select>
      </label>
      {step && <dl className="metrics">
        <div><dt>Previous</dt><dd>{step.round ? fmt(step.previous[selected]) : '—'}</dd></div>
        <div><dt>Tree change</dt><dd>{step.round ? signed(step.contribution(x)) : '—'}</dd></div>
        <div><dt>Prediction</dt><dd>{fmt(step.prediction[selected])}</dd></div>
        <div data-highlight={highlight}><dt>Residual</dt><dd>{signed(step.residual[selected])}</dd></div>
      </dl>}
    </div>
  </div>
}

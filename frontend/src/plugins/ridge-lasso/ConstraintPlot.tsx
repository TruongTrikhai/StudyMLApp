import { Fragment, useId } from 'react'
import type { SceneProps } from '../../registry'
import { targetColors } from '../../core/lesson/targets'
import { format, type readFit } from './adapter'
import { constraintGeometry, errorContour } from './geometry'

type PlotProps = Pick<SceneProps, 'preset' | 'target' | 'onSelectTarget'> & { fit: ReturnType<typeof readFit> }

export default function ConstraintPlot({ preset, fit, target, onSelectTarget }: PlotProps) {
  const clipId = useId()
  const lasso = preset.params?.mode === 'lasso'
  const name = lasso ? 'L1 diamond' : 'L2 disk'
  const link = lasso ? 'lassoConstraint' : 'ridgeConstraint'
  const selected = target === link
  const { weights, baseline } = fit
  const { radius, tick } = constraintGeometry(lasso, weights, baseline)
  const contour = errorContour(preset.dataset, weights, baseline)
  const scale = 50 / tick
  const r = radius * scale
  const x = baseline[0] * scale, y = -baseline[1] * scale
  const bound = (lasso ? '|w₁| + |w₂|' : '√(w₁² + w₂²)') + ' ≤ ' + format(radius)
  const description = name + ', ' + bound + '. Fit at (' + format(weights[0]) + ', ' +
    format(weights[1]) + '). Least squares at (' + format(baseline[0]) + ', ' + format(baseline[1]) + ').'

  return <figure className="constraint-plot" data-selected={selected} style={{ color: targetColors[link] }}>
    <figcaption>
      <strong>{name}</strong>
      <button type="button" aria-label={'Highlight ' + name} aria-pressed={selected}
        title={'Highlight the ' + name + ' and its formula in Math'}
        onClick={() => onSelectTarget?.(selected ? null : link)}>{bound}</button>
    </figcaption>
    <svg role="img" aria-label={description} viewBox="-150 -150 300 300">
      <defs><clipPath id={clipId}><rect x="-125" y="-125" width="250" height="250" /></clipPath></defs>
      <g stroke="#dce6e1" strokeWidth=".8">
        {[-100, -50, 50, 100].map(pos => <path key={pos} d={`M${pos} -125v250 M-125 ${pos}h250`} />)}
      </g>
      <g className="constraint-region" stroke="currentColor" fill="currentColor" strokeLinejoin="round">
        {r === 0 ? <circle className="origin-halo" r="8" fill="none" /> : lasso
          ? <polygon points={`${r},0 0,${-r} ${-r},0 0,${r}`} />
          : <circle r={r} />}
      </g>
      <path d="M-130 0H130m-4 -3 4 3 -4 3 M0 130V-130m-3 4 3 -4 3 4"
        fill="none" stroke="#657a76" strokeWidth="1" />
      <g className="constraint-ticks" textAnchor="middle">
        {[-2, -1, 1, 2].map(i => <Fragment key={i}>
          <text x={50 * i} y="17">{format(tick * i)}</text>
          <text x="-10" y={-50 * i + 4} textAnchor="end">{format(tick * i)}</text>
        </Fragment>)}
        <text x="-10" y="17">0</text>
        <text className="weight-axis" x="134" y="-8">w₁</text>
        <text className="weight-axis" x="16" y="-129">w₂</text>
      </g>
      {contour && <g clipPath={'url(#' + clipId + ')'}>
        <ellipse className="error-contour" rx={contour.rx * scale} ry={contour.ry * scale}
          transform={`translate(${x} ${y}) rotate(${-contour.angle * 180 / Math.PI})`}
          fill="none" stroke="#ad631f" strokeDasharray="4 3" strokeWidth="1.5" />
      </g>}
      <circle className="ols-point" cx={x} cy={y} r="7" stroke="#566e7e" fill="white" strokeWidth="2" />
      <circle className="fit-point" cx={weights[0] * scale} cy={-weights[1] * scale} r="5"
        fill="#08795a" stroke="white" strokeWidth="1.6" />
    </svg>
    <div className="constraint-key">
      <span>Least squares</span><span>Fit</span>{contour && <span>Same MSE</span>}
    </div>
  </figure>
}

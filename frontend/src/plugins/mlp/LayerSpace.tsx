import { useMemo, useState } from 'react'
import ActivationHeatmap, { type Activation } from '../../ActivationHeatmap'
import { fitPointPlane, PlaneAxes } from '../../core/scene/FeaturePlane'
import { foldingGrid, projectPoint, type FoldGeometry, type FoldStage } from './folding'

const stages: FoldStage[] = ['hidden', 'tanh', 'output', 'input']
const labels = {
  input: 'Standardized input', hidden: 'Hidden · affine', tanh: 'Tanh · activation', output: 'Output · logit',
}
const symbols = { input: 'x', hidden: 'h', tanh: 'a', output: 'ℓ' }
const subscripts = ['₁', '₂', '₃']
const coordinate = new Intl.NumberFormat('en-US', { maximumFractionDigits: 5 })

function Orientation({ angle, symbol }: { angle: number; symbol: string }) {
  return <g className="fold-orientation" transform="translate(34 233)">
    {subscripts.map((sub, i) => {
      const [dx, dy] = projectPoint(subscripts.map((_, j) => Number(i === j)), angle)
      return <g key={sub}>
        <line x1="0" y1="0" x2={dx * 18} y2={-dy * 18} />
        <text x={dx * 26} y={-dy * 26 + 3} textAnchor="middle">{symbol}{sub}</text>
      </g>
    })}
  </g>
}

export default function LayerSpace({ geometry, layers, dataset }: {
  geometry: FoldGeometry; layers: Activation[]; dataset: number[][]
}) {
  const [selectedLayer, setLayer] = useState(0)
  const [point, setPoint] = useState(0)
  const [use3d, setUse3d] = useState(false)
  const [rotation, setRotation] = useState(35)
  const stage = stages[selectedLayer], symbol = symbols[stage]
  const activation = layers[selectedLayer].activation
  const width = activation.shape[1]
  const vectors = useMemo(() => Array.from({ length: activation.shape[0] }, (_, row) =>
    Array.from(activation.values.subarray(row * width, (row + 1) * width))), [activation, width])
  const grid = useMemo(() => foldingGrid(stage, geometry), [stage, geometry])
  const angle = use3d && width >= 3 ? rotation : null
  const plot = useMemo(() => {
    const lines = grid.map(line => line.map(v => projectPoint(v, angle)))
    const dots = vectors.map(v => projectPoint(v, angle))
    const plane = fitPointPlane([...lines.flat(), ...dots, [0, 0]])
    return { plane, dots, paths: lines.map(line =>
      line.map(([x, y]) => plane.px(x) + ',' + plane.py(y)).join(' ')) }
  }, [grid, vectors, angle])
  const { plane } = plot
  const selected = vectors[point]
  return <>
    <figure className="mlp-fold" aria-label="Layer space">
      <figcaption>Layer space</figcaption>
      <div className="fold-controls">
        <label>Activation layer <select value={selectedLayer} onChange={e => setLayer(Number(e.target.value))}>
          {[3, 0, 1, 2].map(i => <option key={i} value={i}>{labels[stages[i]]}</option>)}
        </select></label>
        <label>Training point <select value={point} onChange={e => setPoint(Number(e.target.value))}>
          {dataset.map(([x, y], i) => <option key={i} value={i}>#{i + 1} ({x}, {y})</option>)}
        </select></label>
        {width >= 3 && <label>Projection <select value={use3d ? '3D' : '2D'} onChange={e => setUse3d(e.target.value === '3D')}>
          <option value="2D">2D · units 1–2</option><option value="3D">3D · units 1–3</option>
        </select></label>}
        {angle !== null && <label>Rotation ({rotation}°) <input type="range" aria-label="Rotate layer space"
          min="-180" max="180" value={rotation} onChange={e => setRotation(Number(e.target.value))} /></label>}
      </div>
      <svg viewBox={plane.viewBox} role="img" aria-label={labels[stage] + ' grid and training points'}>
        {angle === null ? <PlaneAxes plane={plane} xLabel={width === 1 ? symbol : symbol + '₁'}
          yLabel={width === 1 ? '' : symbol + '₂'} /> : <Orientation angle={angle} symbol={symbol} />}
        {stage === 'output' && <line className="fold-threshold" x1={plane.px(0)} x2={plane.px(0)} y1={plane.top} y2={plane.bottom} />}
        <g className="fold-grid">{plot.paths.map((points, i) => <polyline key={i} points={points} />)}</g>
        {plot.dots.map(([x, y], i) => <g key={i} className="fold-point" transform={`translate(${plane.px(x)} ${plane.py(y)})`}
          onClick={() => setPoint(i)}>
          <title>Point {i + 1}, class {dataset[i][2]}</title>
          <circle r="7" fill="transparent" />
          {dataset[i][2] === 0 ? <circle className="fold-class-0" r="3.8" />
            : <path className="fold-class-1" d="M 0 -5 L 5 0 L 0 5 L -5 0 Z" />}
        </g>)}
        <circle className="fold-selected" cx={plane.px(plot.dots[point][0])} cy={plane.py(plot.dots[point][1])} r="7" />
      </svg>
      <div className="fold-legend"><span>● Class 0</span><span>◆ Class 1</span>
        {stage === 'output' && <span>Dashed line · logit 0</span>}
      </div>
      <div className="fold-readout">Point {point + 1} · {labels[stage]}{' '}
        <output aria-label="Selected point coordinates" title={selected.join(', ')}>({selected.map(v => coordinate.format(v)).join(', ')})</output>
      </div>
    </figure>
    <ActivationHeatmap layers={layers} selectedLayer={selectedLayer} />
  </>
}

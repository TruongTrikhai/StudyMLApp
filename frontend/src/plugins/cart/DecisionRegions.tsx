import { lazy, Suspense, useState } from 'react'
import { featurePlane, PlaneAxes } from '../../core/scene/FeaturePlane'
import type { DecisionMap } from './regions'
import { useCart } from './CartContext'

const RegionSpace = lazy(() => import('./RegionSpace'))

function RegionPlot({ map }: { map: DecisionMap }) {
  const { bounds, regions, splits, points, colors } = map
  const { selected, pointIndex, selectPoint } = useCart()
  const box = selected && map.nodeBounds[selected.id]
  const plane = featurePlane(bounds)
  const { left, right, top, bottom, px, py } = plane
  return <svg className="cart-region-plot" viewBox={plane.viewBox} role="group" aria-label="CART decision regions in the x₁, x₂ plane">
    {regions.map(region => <rect key={region.leaf} className="cart-region" data-leaf={region.leaf} data-label={region.label}
      x={px(region.xmin)} y={py(region.ymax)} width={px(region.xmax) - px(region.xmin)} height={py(region.ymin) - py(region.ymax)}
      fill={colors.get(region.label)!.fill}>
      <title>Leaf {region.leaf} · Class {region.label}</title>
    </rect>)}
    {splits.map((s, i) => <line className="cart-split-line" key={i} x1={px(s.x1)} y1={py(s.y1)} x2={px(s.x2)} y2={py(s.y2)} />)}
    <rect x={left} y={top} width={right-left} height={bottom-top} stroke="#8aa197" fill="none" />
    {box && <rect className="cart-focus-box" data-node={selected.id} x={px(box.xmin)} y={py(box.ymax)}
      width={px(box.xmax)-px(box.xmin)} height={py(box.ymin)-py(box.ymax)} />}
    {box && selected.left !== -1 && <line className="cart-focus-cut"
      x1={px(selected.feature === 0 ? selected.threshold : box.xmin)} x2={px(selected.feature === 0 ? selected.threshold : box.xmax)}
      y1={py(selected.feature === 1 ? selected.threshold : box.ymin)} y2={py(selected.feature === 1 ? selected.threshold : box.ymax)} />}
    {points.map((point, i) => <g key={i} role="button" tabIndex={0} className="cart-pick-point"
      aria-label={`Point (${point.x}, ${point.y}), class ${point.label}`} aria-pressed={pointIndex === i}
      onClick={() => selectPoint(i)} onKeyDown={e => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectPoint(i) }
      }}>
      <circle cx={px(point.x)} cy={py(point.y)} r="10" fill="transparent" />
      <circle className="cart-training-point" cx={px(point.x)} cy={py(point.y)} r="4.7" fill={colors.get(point.label)!.ink} />
      <title>({point.x}, {point.y}) · Class {point.label}</title>
    </g>)}
    {regions.filter(r => px(r.xmax) - px(r.xmin) >= 70 && py(r.ymin) - py(r.ymax) >= 35).map(r =>
      <text key={r.leaf} x={px(r.xmin) + 5} y={py(r.ymax) + 13} className="cart-region-label">Leaf {r.leaf} · class {r.label}</text>)}
    <PlaneAxes plane={plane} />
  </svg>
}

export default function DecisionRegions({ map }: { map: DecisionMap }) {
  const [view, setView] = useState<'2D' | '3D'>('2D')
  const { pointIndex, selectPoint, clear } = useCart()
  return <figure className="cart-regions" aria-label="Decision regions">
    <header>
      <h3>Decision regions</h3>
      <div className="view-switch" role="group" aria-label="Decision region view">
        {(['2D', '3D'] as const).map(mode => <button key={mode} type="button" aria-pressed={view === mode}
          onClick={() => setView(mode)}>{mode}</button>)}
      </div>
    </header>
    {view === '2D' ? <RegionPlot map={map} /> : <Suspense fallback={<p role="status">Opening the 3D cross section…</p>}><RegionSpace map={map} /></Suspense>}
    <figcaption>
      <strong>{map.regions.length} {map.regions.length === 1 ? 'leaf region' : 'leaf regions'} · {map.correct}/{map.points.length} correct</strong>
      <span>The background shows the predicted class. Dots show the true labels.</span>
      {view === '3D' && <>
        <span>Drag to rotate. Click a point to trace its path.</span>
        <label>Select a point in the 3D scene <select value={pointIndex ?? ''} onChange={e =>
          e.target.value === '' ? clear() : selectPoint(Number(e.target.value))}>
          <option value="">Select a point</option>{map.points.map((p, i) =>
            <option key={i} value={i}>({p.x}, {p.y}) · Class {p.label}</option>)}
        </select></label>
      </>}
      <div className="cart-class-legend">{Array.from(map.colors, ([label, color]) =>
        <span key={label}><i style={{ backgroundColor: color.ink }} />Class {label}</span>)}</div>
    </figcaption>
  </figure>
}

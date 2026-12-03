import { lazy, Suspense, useState } from 'react'
import type { DecisionMap } from './regions'
import { useCart } from './CartContext'

const RegionSpace = lazy(() => import('./RegionSpace'))
const format = new Intl.NumberFormat('vi-VN', { maximumSignificantDigits: 3 })

function ticks(low: number, high: number) {
  const target = (high - low) / 4
  const power = 10 ** Math.floor(Math.log10(target))
  const step = ([1, 2, 5, 10].find(n => n * power >= target) ?? 10) * power
  const start = Math.ceil(low / step), end = Math.floor(high / step)
  return Array.from({ length: end - start + 1 }, (_, i) => (start + i) * step)
}

function RegionPlot({ map }: { map: DecisionMap }) {
  const { bounds, regions, splits, points, colors } = map
  const { selected, pointIndex, selectPoint } = useCart()
  const box = selected && map.nodeBounds[selected.id]
  const left = 35, right = 335, top = 20, bottom = 230
  const px = (v: number) => left + (v - bounds.xmin) / (bounds.xmax - bounds.xmin) * (right - left)
  const py = (v: number) => bottom - (v - bounds.ymin) / (bounds.ymax - bounds.ymin) * (bottom - top)
  return <svg className="cart-region-plot" viewBox="0 0 352 264" role="group" aria-label="Vùng quyết định CART trên mặt phẳng x₁, x₂">
    {regions.map(region => <rect key={region.leaf} className="cart-region" data-leaf={region.leaf} data-label={region.label}
      x={px(region.xmin)} y={py(region.ymax)} width={px(region.xmax) - px(region.xmin)} height={py(region.ymin) - py(region.ymax)}
      fill={colors.get(region.label)!.fill}>
      <title>Lá {region.leaf} · Lớp {region.label}</title>
    </rect>)}
    {splits.map((s, i) => <line className="cart-split-line" key={i} x1={px(s.x1)} y1={py(s.y1)} x2={px(s.x2)} y2={py(s.y2)} />)}
    <rect x={left} y={top} width={right-left} height={bottom-top} stroke="#8aa197" fill="none" />
    {box && <rect className="cart-focus-box" data-node={selected.id} x={px(box.xmin)} y={py(box.ymax)}
      width={px(box.xmax)-px(box.xmin)} height={py(box.ymin)-py(box.ymax)} />}
    {box && selected.left !== -1 && <line className="cart-focus-cut"
      x1={px(selected.feature === 0 ? selected.threshold : box.xmin)} x2={px(selected.feature === 0 ? selected.threshold : box.xmax)}
      y1={py(selected.feature === 1 ? selected.threshold : box.ymin)} y2={py(selected.feature === 1 ? selected.threshold : box.ymax)} />}
    {points.map((point, i) => <g key={i} role="button" tabIndex={0} className="cart-pick-point"
      aria-label={`Điểm (${point.x}, ${point.y}), lớp ${point.label}`} aria-pressed={pointIndex === i}
      onClick={() => selectPoint(i)} onKeyDown={e => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectPoint(i) }
      }}>
      <circle cx={px(point.x)} cy={py(point.y)} r="10" fill="transparent" />
      <circle className="cart-training-point" cx={px(point.x)} cy={py(point.y)} r="4.7" fill={colors.get(point.label)!.ink} />
      <title>({point.x}, {point.y}) · Lớp {point.label}</title>
    </g>)}
    {regions.filter(r => px(r.xmax) - px(r.xmin) >= 70 && py(r.ymin) - py(r.ymax) >= 35).map(r =>
      <text key={r.leaf} x={px(r.xmin) + 5} y={py(r.ymax) + 13} className="cart-region-label">Lá {r.leaf} · lớp {r.label}</text>)}
    <g className="cart-ticks">
      {ticks(bounds.xmin, bounds.xmax).map(t => <g key={t}>
        <line x1={px(t)} x2={px(t)} y1={bottom} y2={bottom+4} /><text x={px(t)} y={bottom+16} textAnchor="middle">{format.format(t)}</text>
      </g>)}
      {ticks(bounds.ymin, bounds.ymax).map(t => <g key={t}>
        <line x1={left-4} x2={left} y1={py(t)} y2={py(t)} /><text x={left-7} y={py(t)+4} textAnchor="end">{format.format(t)}</text>
      </g>)}
    </g>
    <g className="cart-axis-label"><text x={right} y={bottom+25}>x₁</text><text x={left-17} y={top-7}>x₂</text></g>
  </svg>
}

export default function DecisionRegions({ map }: { map: DecisionMap }) {
  const [view, setView] = useState<'2D' | '3D'>('2D')
  const { pointIndex, selectPoint, clear } = useCart()
  return <figure className="cart-regions" aria-label="Vùng quyết định">
    <header>
      <h3>Vùng quyết định</h3>
      <div className="view-switch" role="group" aria-label="Góc nhìn vùng quyết định">
        {(['2D', '3D'] as const).map(mode => <button key={mode} type="button" aria-pressed={view === mode}
          onClick={() => setView(mode)}>{mode}</button>)}
      </div>
    </header>
    {view === '2D' ? <RegionPlot map={map} /> : <Suspense fallback={<p role="status">Đang mở lát cắt 3D…</p>}><RegionSpace map={map} /></Suspense>}
    <figcaption>
      <strong>{map.regions.length} vùng lá · {map.correct}/{map.points.length} điểm đúng</strong>
      <span>Nền biểu thị lớp dự đoán. Chấm biểu thị nhãn thật.</span>
      {view === '3D' && <>
        <span>Kéo để xoay. Bấm một chấm để xem đường đi.</span>
        <label>Chọn điểm trong cảnh 3D <select value={pointIndex ?? ''} onChange={e =>
          e.target.value === '' ? clear() : selectPoint(Number(e.target.value))}>
          <option value="">Chọn điểm</option>{map.points.map((p, i) =>
            <option key={i} value={i}>({p.x}, {p.y}) · Lớp {p.label}</option>)}
        </select></label>
      </>}
      <div className="cart-class-legend">{Array.from(map.colors, ([label, color]) =>
        <span key={label}><i style={{ backgroundColor: color.ink }} />Lớp {label}</span>)}</div>
    </figcaption>
  </figure>
}

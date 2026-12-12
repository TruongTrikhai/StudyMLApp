import { useRef, useState } from 'react'
import type { PointerEvent, ReactNode } from 'react'
import type { fitPointPlane } from '../../core/scene/FeaturePlane'
import { useKMeans } from './KMeansContext'
import { POINT_LIMIT } from './index'

type Position = [number, number]
type Stroke = { pointer: number; positions: Position[]; last?: Position }

export function PointBrush({ plane, children }: { plane: ReturnType<typeof fitPointPlane>; children: ReactNode }) {
  const { preset, addPoints, edit } = useKMeans()
  const space = edit ? Math.max(0, POINT_LIMIT - preset.dataset.length) : 0
  const stroke = useRef<Stroke | null>(null)
  const [preview, setPreview] = useState<Position[]>([])
  const [cursor, setCursor] = useState<Position | null>(null)
  const { left, right, top, bottom, bounds } = plane
  const toPoint = ([x, y]: Position) => [
    bounds.xmin + (x - left) / (right - left) * (bounds.xmax - bounds.xmin),
    bounds.ymin + (bottom - y) / (bottom - top) * (bounds.ymax - bounds.ymin),
  ]

  function sample(e: PointerEvent<SVGGElement>) {
    const active = stroke.current
    if (!active || e.pointerId !== active.pointer || active.positions.length >= space) return
    if (active.last && Math.hypot(e.clientX - active.last[0], e.clientY - active.last[1]) < 8) return
    const matrix = e.currentTarget.getScreenCTM()
    if (!matrix) return
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(matrix.inverse())
    if (p.x < left || p.x > right || p.y < top || p.y > bottom) return
    active.positions.push([p.x, p.y])
    active.last = [e.clientX, e.clientY]
    setPreview(active.positions.slice())
  }
  function clear() {
    stroke.current = null
    setPreview([])
  }
  return <g className="kmeans-brush" role="button" aria-label="Draw points" aria-disabled={!space} tabIndex={space ? 0 : -1}
      onPointerDown={e => {
        if (!space || e.button !== 0 || stroke.current) return
        stroke.current = { pointer: e.pointerId, positions: [] }
        e.currentTarget.setPointerCapture(e.pointerId)
        setCursor(null)
        sample(e)
      }} onPointerMove={sample} onPointerUp={e => {
        if (e.pointerId !== stroke.current?.pointer) return
        sample(e)
        const points = stroke.current.positions.map(toPoint)
        clear()
        addPoints(points)
      }} onPointerCancel={e => { if (stroke.current?.pointer === e.pointerId) clear() }}
      onLostPointerCapture={e => { if (stroke.current?.pointer === e.pointerId) clear() }}
      onFocus={() => setCursor([(left + right) / 2, (top + bottom) / 2])} onBlur={() => setCursor(null)}
      onKeyDown={e => {
        if (!space) return
        const [x, y] = cursor ?? [(left + right) / 2, (top + bottom) / 2]
        if (e.key === 'Enter' || e.key === ' ') addPoints([toPoint([x, y])])
        else if (e.key === 'ArrowLeft') setCursor([Math.max(left, x - 8), y])
        else if (e.key === 'ArrowRight') setCursor([Math.min(right, x + 8), y])
        else if (e.key === 'ArrowUp') setCursor([x, Math.max(top, y - 8)])
        else if (e.key === 'ArrowDown') setCursor([x, Math.min(bottom, y + 8)])
        else return
        e.preventDefault()
      }}>
    <rect x={left} y={top} width={right-left} height={bottom-top} fill="transparent" />
    {children}
    <g pointerEvents="none" aria-hidden="true">
      {preview.map(([x,y], i) => <circle key={i} cx={x} cy={y} r={3.5} fill="#43574e" />)}
      {cursor && space > 0 && <circle cx={cursor[0]} cy={cursor[1]} r={7} fill="none" stroke="#173e39" strokeDasharray="3 2" />}
    </g>
  </g>
}

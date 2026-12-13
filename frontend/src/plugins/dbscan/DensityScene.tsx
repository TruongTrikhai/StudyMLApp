import { useMemo } from 'react'
import type { SceneProps } from '../../registry'
import { fitPointPlane, PlaneAxes } from '../../core/scene/FeaturePlane'
import { targetColors } from '../../core/lesson/targets'
import { roles, pointList } from './adapter'
import { MAX_EPS } from './index'
import { useScan } from './ScanContext'
import './density.css'

export { Provider } from './ScanContext'

const palette = ['#2269a2', '#973f82', '#08775b', '#a45414']
const color = (label: number) => palette[label] ?? 'hsl(' + (label * 137.5 % 360) + ' 56% 36%)'

function PointPlane({ highlighted }: { highlighted: boolean }) {
  const { scan, point, neighbors, inspect, data } = useScan()
  // Keep the same scale across slider changes and fit the full disk at every point.
  const plane = useMemo(() => fitPointPlane(data, { width: 376, radius: MAX_EPS }), [data])
  const { px, py } = plane
  const cx = px(data[point][0]), cy = py(data[point][1])
  return <svg className="density-plane" viewBox={plane.viewBox} role="group" aria-label="DBSCAN point map">
    <PlaneAxes plane={plane} grid />
    {scan && <g className="density-radius" stroke={targetColors.dbscanRadius}>
      <circle cx={cx} cy={cy} r={px(scan.eps) - px(0)} strokeWidth={highlighted ? 3 : 1.6}
        strokeDasharray={highlighted ? undefined : '5 3'} fill="#f6c05d" fillOpacity={highlighted ? .34 : .15} />
      {neighbors.map(i => i !== point && <line key={i} x1={cx} y1={cy}
        x2={px(data[i][0])} y2={py(data[i][1])} strokeOpacity=".65" />)}
    </g>}
    {data.map(([x, y], i) => {
      const kind = scan?.kinds[i] ?? 0, label = scan?.labels[i] ?? -2
      const selected = !!scan && point === i
      const name = 'Point ' + (i + 1) + ' · ' + roles[kind] + (label >= 0 ? ' · C' + label : '')
      return <g key={i} transform={`translate(${px(x)},${py(y)})`}
        className="density-point" data-kind={roles[kind]} data-changed={!!scan?.changes[i]}
        role="button" aria-label={name} aria-pressed={selected} aria-disabled={!scan}
        tabIndex={scan ? 0 : -1} onClick={() => inspect(i)}
        onKeyDown={e => {
          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); inspect(i) }
        }}>
        <title>{name} ({x}, {y})</title>
        <circle className="point-hit" r="11" fill="transparent" />
        {selected && <circle r="9.5" stroke="#976014" strokeWidth="2" fill="none" />}
        {kind === 3
          ? <path d="M-4 -4L4 4 M-4 4L4 -4" stroke="#a33c28" strokeWidth="3" strokeLinecap="round" />
          : <circle r={kind ? 6 : 4.5} fill={kind === 0 ? '#adb8b5' : kind === 1 ? color(label) : 'white'}
            stroke={kind === 2 ? color(label) : 'white'} strokeWidth={kind === 2 ? 2.7 : 1.2} />}
        <text x="7" y="-8">{i + 1}</text>
      </g>
    })}
  </svg>
}

export default function DensityScene({ frame, target }: SceneProps) {
  const { scan, point, data, neighbors, inspect } = useScan()
  if (frame && !scan) return <p role="alert">Invalid DBSCAN result. Run the model again.</p>
  const focus = scan ? 'P' + (scan.focus + 1) : ''
  const cluster = scan?.labels[scan.focus]
  const title = !scan ? 'Density map' : scan.action === 'start' ? 'Start C' + cluster + ' at ' + focus :
    scan.action === 'expand' ? 'Expand C' + cluster + ' from ' + focus :
    scan.action === 'noise' ? 'Mark ' + focus + ' as noise' : 'Clustering complete'
  return <div className="density-scene">
    <header><h3>{title}</h3>{scan && <span>ε = {scan.eps} · Min samples = {scan.minimum}</span>}</header>
    <PointPlane highlighted={target === 'dbscanRadius'} />
    <div className="density-key">
      <span>● Core</span><span>○ Border</span><span>× Noise</span><span>• Pending</span>
    </div>
    {!scan ? <p>Run the model to follow the search. Select any point to inspect its neighborhood.</p> : <>
      <dl className="metrics">
        <div><dt>Clusters</dt><dd>{scan.clusters.size}</dd></div>
        {[1, 2, 3, 0].map(k => <div key={k}><dt>{roles[k]}</dt><dd>{scan.totals[k]}</dd></div>)}
      </dl>
      <div className="density-inspector">
        <label>Inspect point <select value={point} onChange={e => inspect(Number(e.target.value))}>
          {data.map(([x, y], i) => <option key={i} value={i}>P{i + 1} ({x}, {y})</option>)}
        </select></label>
        <strong>{roles[scan.kinds[point]]}{scan.labels[point] >= 0 && ' · C' + scan.labels[point]}</strong>
        <p>{neighbors.length} within ε, including P{point + 1} itself</p>
        <div className="density-members">{pointList(neighbors)}</div>
      </div>
      {scan.action !== 'finish' && <p className="density-change">
        {scan.action === 'noise' ? focus + ' can still join a cluster as a border point.' :
          scan.added.length ? 'Added to C' + cluster + ' · ' + pointList(scan.added) : 'All neighbors already have a cluster.'}
        {scan.promoted.length > 0 && <strong> Noise → border · {pointList(scan.promoted)}</strong>}
      </p>}
      {scan.action === 'finish' && <div className="density-labels" aria-label="Cluster membership">
        {Array.from(scan.clusters, ([id, points]) => <div key={id}>
          <b style={{ color: color(id) }}>C{id}</b><span>{pointList(points)}</span>
        </div>)}
        {scan.totals[3] > 0 && <div><b>Noise</b><span>{pointList(data.flatMap((_, i) => scan.labels[i] === -1 ? [i] : []))}</span></div>}
      </div>}
    </>}
  </div>
}

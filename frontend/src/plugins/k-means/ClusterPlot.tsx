import { useMemo } from 'react'
import { Delaunay } from 'd3-delaunay'
import { fitPointPlane, PlaneAxes } from '../../core/scene/FeaturePlane'
import { useCenterMotion } from './useCenterMotion'
import { useKMeans } from './KMeansContext'
import { POINT_LIMIT } from './index'
import { PointBrush } from './PointBrush'

const colors = ['#22648c', '#ae4d19', '#5c4593', '#16705d', '#963e69']
export function clusterColor(id: number) {
  return colors[id] ?? `hsl(${(id * 137.5) % 360}, 55%, 35%)`
}

interface Props {
  points: number[][]
  labels?: ArrayLike<number>
  centers?: ArrayLike<number>
  step?: number
  duration?: number
}

export function ClusterPlot({ points, labels, centers, step, duration = 0 }: Props) {
  const plane = useMemo(() => fitPointPlane(points), [points])
  const { px, py } = plane
  const shown = useCenterMotion(centers, step, duration)
  const moving = shown !== centers
  const { phase, focus, iteration } = useKMeans()
  const group = phase === 'update' ? iteration?.previous?.[focus] : labels?.[focus]
  const diagram = useMemo(() => {
    if (!shown) return null
    // The runner breaks ties in favor of the first cluster, including coincident centers.
    const sites: { x: number; y: number; cluster: number }[] = []
    const seen = new Set<string>()
    for (let i = 0; i < shown.length; i += 2) {
      const x = plane.px(shown[i]), y = plane.py(shown[i + 1]), key = x + ',' + y
      if (seen.has(key)) continue
      seen.add(key)
      sites.push({ x, y, cluster: i / 2 })
    }
    const mesh = Delaunay.from(sites, s => s.x, s => s.y)
    const cells = mesh.voronoi([plane.left, plane.top, plane.right, plane.bottom])
    return { mesh, sites, cells }
  }, [shown, plane])
  return <figure className="kmeans-plot">
    <svg viewBox={plane.viewBox} role="group" aria-busy={moving} aria-label="K-Means data points and cluster centers">
      {diagram?.sites.map(({ cluster }, i) => <path className="kmeans-cell" key={cluster}
        d={diagram.cells.renderCell(i)} fill={clusterColor(cluster)} stroke={clusterColor(cluster)} />)}
      <PlaneAxes plane={plane} grid />
      <PointBrush plane={plane}>
      {!moving && shown && group !== undefined && phase === 'assign' && <line className="kmeans-distance"
        x1={px(points[focus][0])} y1={py(points[focus][1])}
        x2={px(shown[2 * group])} y2={py(shown[2 * group + 1])} />}
      {points.map(([x, y], i) => {
        const cx = px(x), cy = py(y)
        const cluster = moving && diagram ? diagram.sites[diagram.mesh.find(cx, cy)].cluster : labels?.[i]
        return <circle className="kmeans-point" key={i} cx={cx} cy={cy} r={4.7}
          fill={cluster === undefined ? '#677770' : clusterColor(cluster)}>
          <title>Point ({x}, {y}){cluster !== undefined && ' · Cluster ' + cluster}</title>
        </circle>
      })}
      {!moving && phase === 'update' && iteration?.previous && <g className="kmeans-update-group">
        {points.map(([x, y], i) => iteration.previous![i] === group &&
          <circle key={i} cx={px(x)} cy={py(y)} r={6.5} />)}
      </g>}
      {shown && Array.from({ length: shown.length / 2 }, (_, id) => {
        const x = shown[2 * id], y = shown[2 * id + 1], cx = px(x), cy = py(y)
        return <g key={id} color={clusterColor(id)}>
          <title>Cluster center {id} ({x}, {y})</title>
          <circle className="kmeans-center" cx={cx} cy={cy} r={9} fill="none" stroke="currentColor" />
          <text className="kmeans-center-label" x={cx + 9} y={cy - 9} fill="currentColor">C{id}</text>
        </g>
      })}
      </PointBrush>
    </svg>
    <figcaption role="status">{points.length < POINT_LIMIT
      ? 'Click to add a point or drag to draw several. To use the keyboard, tab to the plot, move with the arrow keys, and press Enter to add a point.'
      : <><strong>The dataset has reached the {POINT_LIMIT.toLocaleString('en-US')}-point limit.</strong> Drawing is off. You can still change K or the seed, or choose another dataset.</>}</figcaption>
  </figure>
}

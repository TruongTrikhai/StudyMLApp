import type { SceneProps } from '../../registry'
import { ClusterPlot, clusterColor } from './ClusterPlot'
import { format, pointText, useKMeans } from './KMeansContext'
import './iterations.css'

export { Provider } from './KMeansContext'
export { Controls } from './KMeansControls'

export default function IterationLog({ frame, preset, playbackStepMs }: SceneProps) {
  const { iteration } = useKMeans()
  if (!preset.dataset.length) return <p>Chưa có điểm dữ liệu.</p>
  if (frame && !iteration) return <p role="alert">Dữ liệu vòng lặp K-Means không hợp lệ.</p>
  return <section className="kmeans-log" aria-label="Nhật ký K-Means">
    {frame && iteration && <header><h3>{frame.stepId === 0 ? 'Khởi tạo' : 'Vòng ' + frame.stepId}</h3>
      <dl><dt>Tổng bình phương khoảng cách (SSE)</dt><dd>{format(iteration.sse)}</dd></dl></header>}
    <ClusterPlot points={preset.dataset} centers={iteration?.centers} labels={iteration?.labels}
      step={frame?.stepId} duration={(playbackStepMs ?? 0) * 0.7} />
    {iteration && <div className="kmeans-table"><table aria-label="Tâm và nhãn cụm">
      <thead><tr><th scope="col">Cụm</th><th scope="col">Tâm (x; y)</th><th scope="col">Điểm được gán</th></tr></thead>
      <tbody>{iteration.members.map((indices, cluster) => <tr key={cluster}>
        <th scope="row"><i className="kmeans-swatch" aria-hidden="true" style={{ backgroundColor: clusterColor(cluster) }} />{cluster}</th>
        <td>{pointText(iteration.centers[2 * cluster], iteration.centers[2 * cluster + 1])}</td>
        <td>{indices.length ? indices.map(i => pointText(preset.dataset[i][0], preset.dataset[i][1])).join(' · ') : 'Cụm rỗng'}</td>
      </tr>)}</tbody>
    </table></div>}
  </section>
}

import { CodeLine } from '../../core/lesson/LessonPanel'
import { pointList, roles } from './adapter'
import { useScan } from './ScanContext'

export function NeighborhoodCheck() {
  const { scan, point, neighbors } = useScan()
  if (!scan) return <p>Run the model and select a point to count its neighbors.</p>
  const core = neighbors.length >= scan.minimum
  const nearbyCore = neighbors.filter(i => scan.kinds[i] === 1)
  return <div className="density-example">
    <strong>P{point + 1} · {roles[scan.kinds[point]]}</strong><br />
    {neighbors.length} {core ? '≥' : '<'} {scan.minimum} · {core ? 'Meets the core threshold.' : 'Cannot expand a cluster.'}
    <br />Within ε = {scan.eps} · {pointList(neighbors)}
    {!core && scan.action === 'finish' && <div>
      {nearbyCore.length ? 'Reached by core points · ' + pointList(nearbyCore) : 'No core point reaches this point.'}
    </div>}
  </div>
}

export function ScanCode() {
  const { scan } = useScan()
  const focus = scan ? 'P' + (scan.focus + 1) : ''
  const action = scan?.action
  return <>
    <ol className="code-lines">
      <CodeLine>Count neighbors within ε for every point, including itself.</CodeLine>
      <CodeLine active={action === 'noise'}>Scan unassigned points in order. Mark a non-core point as noise for now.</CodeLine>
      <CodeLine active={action === 'start'}>At an unassigned core point, start a cluster. Add its neighbors and queue newly found core points.</CodeLine>
      <CodeLine active={action === 'expand'}>Expand from the next queued core point. Add its unassigned neighbors, including earlier noise. Queue only new core points.</CodeLine>
      <CodeLine active={action === 'finish'}>When the queue empties, resume scanning. Return labels after every point has been considered.</CodeLine>
    </ol>
    {scan && <p className="density-example">
      {action === 'finish' ? 'Clusters found · ' + scan.clusters.size + ' / Noise points · ' + scan.totals[3] :
        action === 'noise' ? focus + ' falls below the threshold (' + scan.counts[scan.focus] + ' < ' + scan.minimum + ').' :
        focus + ' added ' + (scan.added.length ? pointList(scan.added) : 'no new points') +
          ' to C' + scan.labels[scan.focus] + '.'}
      {scan.promoted.length > 0 && ' Now on the border · ' + pointList(scan.promoted)}
    </p>}
  </>
}

import { CodeLine } from '../../core/lesson/LessonPanel'
import type { ReactNode } from 'react'
import { format, pointText, useKMeans } from './KMeansContext'

export function PhaseFormula({ phase, children }: { phase: 'assign' | 'update'; children: ReactNode }) {
  return useKMeans().phase === phase ? <>{children}</> : null
}

export function PhaseControls() {
  const { preset, iteration, phase, setPhase, focus, selectPoint } = useKMeans()
  return <>
    <div className="kmeans-phase" role="group" aria-label="K-Means calculations">
      <button type="button" aria-pressed={phase === 'assign'} onClick={() => setPhase('assign')}>Assign clusters</button>
      <button type="button" disabled={!iteration?.previous} aria-pressed={phase === 'update'}
        onClick={() => setPhase('update')}>Update centers</button>
    </div>
    <label className="kmeans-inspect">Selected point
      <input type="number" min={1} max={preset.dataset.length} step={1} value={focus + 1} onChange={e => {
        const i = e.currentTarget.valueAsNumber
        if (Number.isInteger(i) && i >= 1 && i <= preset.dataset.length) selectPoint(i - 1)
      }} />
    </label>
  </>
}

export function PhaseNumbers() {
  const { preset, iteration, phase, focus } = useKMeans()
  if (!iteration) return <p>Run the model to see the calculation for the selected point.</p>
  const { centers, labels, previous } = iteration
  if (phase === 'update' && previous) {
    const group = previous[focus]
    let count = 0, sumX = 0, sumY = 0
    preset.dataset.forEach(([x, y], i) => {
      if (previous[i] === group) { count++; sumX += x; sumY += y }
    })
    return <p className="kmeans-example">In the previous iteration, point {focus + 1} belonged to C{group}. {count} outlined points in the plot give the new center C{group} = ({format(sumX)} / {count}, {format(sumY)} / {count}) ≈ {pointText(centers[2*group], centers[2*group+1])}.</p>
  }
  const [x, y] = preset.dataset[focus]
  const group = labels[focus], cx = centers[2*group], cy = centers[2*group+1]
  const squared = (x-cx)**2 + (y-cy)**2
  return <p className="kmeans-example">Point {focus + 1} {pointText(x,y)} is assigned to C{group} {pointText(cx,cy)}. Squared distance d² = ({format(x)} − {format(cx)})² + ({format(y)} − {format(cy)})² ≈ {format(squared)}. Distance d ≈ {format(Math.sqrt(squared))}.</p>
}

export function PhaseCode() {
  const { phase, iteration } = useKMeans()
  return <ol className="code-lines">
    <CodeLine>Choose K points as initial centers using the seed.</CodeLine>
    <CodeLine active={!!iteration && phase === 'assign'}>Assign clusters. For each point, compare d² to each center and choose the nearest cluster. Record the labels and SSE.</CodeLine>
    <CodeLine active={!!iteration?.previous && phase === 'update'}>Update centers. Average the points assigned to each cluster. Empty clusters keep their previous centers.</CodeLine>
    <CodeLine>Repeat the assignment with the new centers. Stop when the labels stay the same or the iteration limit is reached.</CodeLine>
  </ol>
}

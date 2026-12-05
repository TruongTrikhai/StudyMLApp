import type { ReactNode } from 'react'
import { CodeLine } from '../../core/lesson/LessonPanel'
import { coordinate, percent, triple, usePca } from './PcaContext'
import type { Phase } from './PcaContext'

const steps = { center: 'Centering', project: 'Projection', variance: 'Explained variance ratio' } as const

export function PhaseControls() {
  const { phase, setPhase } = usePca()
  return <div className="pca-phases" role="group" aria-label="PCA concepts">
    {(Object.keys(steps) as Phase[]).map(key => <button key={key} type="button"
      aria-pressed={key === phase} onClick={() => setPhase(key)}>{steps[key]}</button>)}
  </div>
}

export function Formula({ phase, children }: { phase: Phase; children: ReactNode }) {
  return phase === usePca().phase ? <>{children}</> : null
}

export function Substitution() {
  const { result, dataset, index, phase } = usePca()
  if (!result) return <p>Run the model to substitute values from the selected dataset into the formula.</p>
  const { mean, scores, space, variance, ratios } = result
  const point = dataset[index]
  let calculation: ReactNode
  if (phase === 'center') {
    const centered = point.map((v, j) => v - mean[j])
    calculation = <>Point {index + 1} has centered vector u = {triple(point)} − {triple(mean)} = {triple(centered)}.</>
  } else if (phase === 'project') {
    const [z1, z2, z3] = scores.subarray(3 * index, 3 * index + 3)
    calculation = <>Point {index + 1} has plane coordinates ({coordinate(z1)}, {coordinate(z2)}). In x, y, z coordinates, the projection is {triple(space.coordinatesAt(index, 1))}. The distance from the original point to the plane is |{coordinate(z3)}| = {coordinate(Math.abs(z3))}.</>
  } else if (ratios.some(r => r > 0)) {
    calculation = <>The variances along PC1, PC2, and PC3 are {triple(variance)}. The plane retains {percent.format(ratios[0])} + {percent.format(ratios[1])} = {percent.format(ratios[0] + ratios[1])}. The share discarded along PC3 is {percent.format(ratios[2])}.</>
  } else {
    calculation = <>All points coincide, so the total variance is zero. Each axis has zero variance.</>
  }
  return <p className="pca-substitution">{calculation}</p>
}

export function PcaCode() {
  const { result, phase } = usePca()
  return <ol className="code-lines">
    <CodeLine active={!!result && phase === 'center'} stepLabel={steps.center}>Compute the mean μ of each column. For each point x, set u = x − μ.</CodeLine>
    <CodeLine>Apply SVD to the matrix of centered rows u. Order the axes v₁, v₂, v₃ by decreasing variance.</CodeLine>
    <CodeLine active={!!result && phase === 'project'} stepLabel={steps.project}>Compute zⱼ = u · vⱼ. Reconstruct the projection as μ + z₁v₁ + z₂v₂.</CodeLine>
    <CodeLine active={!!result && phase === 'variance'} stepLabel={steps.variance}>Compute λⱼ from the zⱼ values of all points. Divide λ₁ + λ₂ by the total variance if it is positive.</CodeLine>
  </ol>
}

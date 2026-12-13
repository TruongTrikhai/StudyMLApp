import { createContext, useContext, useMemo } from 'react'
import type { PropsWithChildren } from 'react'
import { CodeLine } from '../../core/lesson/LessonPanel'
import type { Preset, SceneProps } from '../../registry'
import { coordinateScores, format, readFit } from './adapter'

const Context = createContext<ReturnType<typeof readFit> | null>(null)

// Both the plot and the lesson follow the accepted Python frame, even during a pending slider update.
export function Provider({ frame, preset, children }: PropsWithChildren<SceneProps>) {
  const fit = useMemo(() => {
    try {
      return frame && readFit(frame, preset.dataset.length)
    } catch {
      return null
    }
  }, [frame, preset.dataset])
  return <Context.Provider value={fit}>{children}</Context.Provider>
}

export function useFit() {
  return useContext(Context)
}

export function FitCode({ preset }: { preset: Preset }) {
  const fit = useFit()
  const lasso = preset.params?.mode === 'lasso'
  const penalized = !!fit && fit.alpha > 0
  const scores = fit && penalized && lasso ? coordinateScores(preset.dataset, fit) : null

  return <div className="fit-code">
    <ol className="code-lines">
      <CodeLine>Center X and y. Fit the least-squares weights.</CodeLine>
      <CodeLine active={fit?.alpha === 0}>If α = 0, keep those weights.</CodeLine>
      {lasso ? <>
        <CodeLine>Otherwise start at w = (0, 0). For each feature j, let k be the other feature.<br />
          g = mean(xⱼ²)<br />ρ = mean(xⱼ · (y − xₖwₖ))
        </CodeLine>
        <CodeLine active={penalized}>
          If g = 0 or |ρ| ≤ α, set wⱼ = 0. Otherwise use sign(ρ) (|ρ| − α) / g. Repeat until stable.
        </CodeLine>
      </> : <CodeLine active={penalized}>
        Otherwise append √α times the identity matrix to X and two zeros to y. Solve this larger least-squares system.
      </CodeLine>}
      <CodeLine>Set b = mean(y) − mean(X) · w using the original data. Predict Xw + b and compute MSE.</CodeLine>
    </ol>
    <div className="fit-summary">
      <strong>{!fit ? 'Run a fit or select a penalty' : (scores ? 'Lasso threshold' :
        penalized ? 'Ridge fit' : 'Least squares') + ' · α = ' + format(fit.alpha)}</strong>
      {['w₁', 'w₂'].map((label, j) => {
        const zero = fit?.weights[j] === 0
        return <div key={label} data-zero={zero}>
          <span>{label} = {fit ? format(fit.weights[j]) : '—'}</span>
          {scores && fit && <span>|ρ| = {format(Math.abs(scores[j]))} {zero ? '≤' : '>'} {format(fit.alpha)}</span>}
        </div>
      })}
    </div>
  </div>
}

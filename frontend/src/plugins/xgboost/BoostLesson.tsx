import { createContext, useContext, useMemo, useState } from 'react'
import type { PropsWithChildren } from 'react'
import type { SceneProps } from '../../registry'
import { fmt, readBoost, signed, summarizeLeaves } from './adapter'

function useBoostModel({ frame, preset }: SceneProps) {
  const [selected, select] = useState(0)
  const data = preset.dataset
  const step = useMemo(() => frame && readBoost(frame, data.length), [frame, data])
  const leaves = useMemo(() => step ? summarizeLeaves(data, step) : [], [data, step])
  const [x, y] = data[selected]
  const leaf = step && leaves[step.leafIndex(x)]
  return { data, step, selected, select, x, y, leaves, leaf }
}

const Context = createContext<ReturnType<typeof useBoostModel> | null>(null)

export function Provider({ children, ...props }: PropsWithChildren<SceneProps>) {
  const model = useBoostModel(props)
  return <Context.Provider value={model}>{children}</Context.Provider>
}

export function useBoost() {
  const model = useContext(Context)
  if (!model) throw new Error('Missing XGBoost session.')
  return model
}

export function WorkedUpdate() {
  const { step, selected, leaf, y } = useBoost()
  if (!step) return <p>Run the model to see the calculation for the selected point.</p>
  const prediction = fmt(step.prediction[selected])
  const shift = leaf && (leaf.change < 0 ? ' − ' : ' + ') + fmt(Math.abs(leaf.change))
  return <div className="boost-example">
    <strong>P{selected + 1} · {leaf ? 'Tree ' + step.round + ' · ' + leaf.rule : 'Starting mean'}</strong>
    {leaf ? <>
      <span>Sum of previous residuals · {fmt(leaf.sum)}</span>
      <span>Tree change</span>
      <b>{fmt(step.rate)} × {fmt(leaf.sum)} / ({leaf.members.length} + 1) ≈ {signed(leaf.change)}</b>
      <span>Prediction</span>
      <b>{fmt(step.previous[selected])}{shift} ≈ {prediction}</b>
    </> : <span>Every point starts at {prediction}.</span>}
    <span>Remaining residual</span>
    <b>{fmt(y)} − {prediction} ≈ {signed(step.residual[selected])}</b>
  </div>
}

export function TracePoint() {
  const { step, selected, leaf, x, y } = useBoost()
  if (!step) return null
  return <div className="boost-example">
    <strong>P{selected + 1} · x = {fmt(x)} · target {fmt(y)}</strong>
    {leaf ? <>
      <span>{leaf.rule} · {leaf.members.map(i => 'P' + (i + 1)).join(', ')}</span>
      <span>Apply {signed(leaf.change)} to each of these points.</span>
      <span>Absolute error · {fmt(Math.abs(y - step.previous[selected]))} → {fmt(Math.abs(step.residual[selected]))}</span>
    </> : <span>Initial prediction · {fmt(step.prediction[selected])}</span>}
  </div>
}

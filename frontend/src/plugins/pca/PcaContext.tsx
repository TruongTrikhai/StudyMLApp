import { createContext, useCallback, useContext, useMemo, useState } from 'react'
import type { PropsWithChildren } from 'react'
import type { Frame, SceneProps } from '../../registry'
import { pcaSpace } from './space'

export const number = new Intl.NumberFormat('en-US', { maximumFractionDigits: 4, useGrouping: false })
export const percent = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 2 })
export const coordinate = (value: number) => number.format(value).replace(/^-0$/, '0')
export const triple = (row: ArrayLike<number>) => '(' + Array.from(row, coordinate).join(', ') + ')'
export type Phase = 'center' | 'project' | 'variance'

function readResult(frame: Frame, dataset: number[][]) {
  function tensor(id: number, shape: number[]) {
    const t = frame.tensors.find(item => item.tensorId === id)
    if (t?.dtype === 'f32' && t.shape.length === shape.length &&
        shape.every((size, i) => t.shape[i] === size)) return t.values
  }
  const mean = tensor(1, [3]), axes = tensor(2, [3, 3])
  const variance = tensor(3, [3]), ratios = tensor(4, [3]), scores = tensor(5, [dataset.length, 3])
  if (!mean || !axes || !variance || !ratios || !scores) return null
  return { mean, axes, variance, ratios, scores, space: pcaSpace(dataset, axes, scores) }
}

function useModel({ frame, preset }: SceneProps) {
  const [phase, setPhase] = useState<Phase>('center')
  const [selection, setSelection] = useState<{ sessionId: number; index: number } | null>(null)
  const result = useMemo(() => frame && readResult(frame, preset.dataset), [frame, preset.dataset])
  const sessionId = frame?.sessionId
  const index = selection && selection.sessionId === sessionId ? selection.index : 0
  const selectPoint = useCallback((i: number) => {
    if (sessionId !== undefined) setSelection({ sessionId, index: i })
  }, [sessionId])
  return { result, dataset: preset.dataset, index, selectPoint, phase, setPhase }
}

const Context = createContext<ReturnType<typeof useModel> | null>(null)
export function Provider({ children, ...props }: PropsWithChildren<SceneProps>) {
  const model = useModel(props)
  return <Context.Provider value={model}>{children}</Context.Provider>
}
export function usePca() {
  const model = useContext(Context)
  if (!model) throw new Error('The PCA lesson requires data from the current session.')
  return model
}

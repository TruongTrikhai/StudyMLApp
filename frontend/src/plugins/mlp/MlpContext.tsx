import { createContext, useContext, useMemo, useState, type PropsWithChildren } from 'react'
import type { Frame, SceneProps } from '../../registry'
import type { FoldStage } from './folding'

// Order of the captured activation tensors in an MLP checkpoint.
export const stages: FoldStage[] = ['hidden', 'tanh', 'output', 'input']
export const labels: Record<FoldStage, string> = {
  input: 'Standardized input', hidden: 'Hidden · affine', tanh: 'Tanh · activation', output: 'Output · logit',
}
export const coordinate = new Intl.NumberFormat('en-US', { maximumFractionDigits: 5 }).format

function readCheckpoint(frame: Frame, samples: number) {
  const trace = frame.tensors.find(t => t.tensorId === 0)
  if (!(trace?.values instanceof Float32Array) || trace.shape.length !== 2
    || trace.shape[0] !== frame.stepId + 1 || trace.shape[1] !== 2) return null
  const matrix = (id: number, rows: number, cols: number) => frame.tensors.find(t =>
    t.tensorId === id && t.dtype === 'f32' && t.shape.length === 2 && t.shape[0] === rows && t.shape[1] === cols)
  const history = trace.values, epoch = history[history.length - 2]
  const layers = []
  for (const [i, name] of stages.slice(0, 3).entries()) {
    const activation = matrix(i + 1, samples, name === 'output' ? 1 : 4)
    if (!activation) return null
    layers.push({ name, call: 1, activation })
  }
  // Older checkpoints contain only the loss trace and the three captured layers.
  if (frame.tensors.length === 4) return { history, epoch, layers, geometry: null }
  const inputs = matrix(4, samples, 2)
  const hidden = matrix(5, 4, 3)?.values, output = matrix(6, 1, 5)?.values
  if (!inputs || !(hidden instanceof Float32Array) || !(output instanceof Float32Array)) return null
  layers.push({ name: 'input' as const, call: 1, activation: inputs })
  return { history, epoch, layers, geometry: { inputs, hidden, output } }
}

function useModel({ frame, preset }: SceneProps) {
  const checkpoint = useMemo(() => frame && readCheckpoint(frame, preset.dataset.length), [frame, preset.dataset.length])
  const [selection, setSelection] = useState<{ sessionId: number; stage: FoldStage; point: number } | null>(null)
  const current = selection && selection.sessionId === frame?.sessionId ? selection : null
  const stage = current?.stage ?? 'hidden', point = current?.point ?? 0
  function selectStage(next: FoldStage) {
    if (frame) setSelection({ sessionId: frame.sessionId, stage: next, point })
  }
  function selectPoint(next: number) {
    if (frame) setSelection({ sessionId: frame.sessionId, stage, point: next })
  }
  return { checkpoint, stage, point, selectStage, selectPoint, dataset: preset.dataset }
}

const Context = createContext<ReturnType<typeof useModel> | null>(null)
export function Provider({ children, ...props }: PropsWithChildren<SceneProps>) {
  const model = useModel(props)
  return <Context.Provider value={model}>{children}</Context.Provider>
}
export function useMlp() {
  const model = useContext(Context)
  if (!model) throw new Error('Missing MLP session data.')
  return model
}

import { createContext, useContext, useMemo, useState } from 'react'
import type { PropsWithChildren } from 'react'
import type { Frame, SceneProps } from '../../registry'

import { POINT_LIMIT } from './index'
export const format = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 7, useGrouping: false }).format
export const pointText = (x: number, y: number) => `(${format(x)}, ${format(y)})`
type Phase = 'assign' | 'update'

function readIteration(frame: Frame, pointCount: number) {
  const centers = frame.tensors.find(t => t.tensorId === 1)
  const labels = frame.tensors.find(t => t.tensorId === 2)
  const sse = frame.tensors.find(t => t.tensorId === 3)
  const previous = frame.tensors.find(t => t.tensorId === 4)
  if (centers?.dtype !== 'f32' || centers.shape.length !== 2 || centers.shape[1] !== 2 || centers.shape[0] < 1 ||
      !centers.values.every(Number.isFinite) || labels?.dtype !== 'f32' ||
      labels.shape.length !== 1 || labels.shape[0] !== pointCount ||
      sse?.dtype !== 'f32' || sse.shape.length !== 1 || sse.shape[0] !== 1 ||
      !Number.isFinite(sse.values[0]) || sse.values[0] < 0) return null
  const validLabel = (v: number) => Number.isInteger(v) && v >= 0 && v < centers.shape[0]
  if (previous && (previous.dtype !== 'f32' || previous.shape.length !== 1 ||
      previous.shape[0] !== pointCount || !previous.values.every(validLabel))) return null
  const members = Array.from({ length: centers.shape[0] }, (): number[] => [])
  for (const [i, label] of labels.values.entries()) {
    if (!validLabel(label)) return null
    members[label].push(i)
  }
  return { centers: centers.values, labels: labels.values, members, sse: sse.values[0], previous: previous?.values }
}

function useModel({ frame, preset, onEditPreset }: SceneProps) {
  const [selection, setSelection] = useState<Phase>('assign')
  const [index, selectPoint] = useState(2)
  const iteration = useMemo(() => frame && readIteration(frame, preset.dataset.length), [frame, preset.dataset])
  const phase = iteration?.previous ? selection : 'assign'
  const focus = Math.min(index, preset.dataset.length - 1)
  function addPoints(points: number[][]) {
    const extra = points.slice(0, POINT_LIMIT - preset.dataset.length)
    if (!extra.length) return
    const dataset = preset.dataset.concat(extra)
    selectPoint(dataset.length - 1)
    onEditPreset?.({ ...preset, dataset })
  }
  return { preset, iteration, phase, setPhase: setSelection, focus, selectPoint, addPoints, edit: onEditPreset }
}

const Context = createContext<ReturnType<typeof useModel> | null>(null)
export function Provider({ children, ...props }: PropsWithChildren<SceneProps>) {
  const model = useModel(props)
  return <Context.Provider value={model}>{children}</Context.Provider>
}
export function useKMeans() {
  const model = useContext(Context)
  if (!model) throw new Error('Missing K-Means session data.')
  return model
}

import { createContext, useContext, useMemo, useState } from 'react'
import type { PropsWithChildren } from 'react'
import type { SceneProps } from '../../registry'
import { neighborhood, readScan } from './adapter'

function useScanModel({ frame, preset }: SceneProps) {
  const data = preset.dataset
  const scan = useMemo(() => frame && readScan(frame, data.length), [frame, data])
  // Follow the active query on replay. Keep a chosen point across final-only slider updates.
  const [selection, setSelection] = useState<{ session: number; step: number; point: number }>()
  const step = scan?.action === 'finish' ? -1 : frame?.stepId
  const selected = selection && selection.session === frame?.sessionId && selection.step === step
  const point = selected ? selection.point : scan?.focus ?? 0
  const neighbors = useMemo(() => {
    if (!scan) return []
    return point === scan.focus ? Array.from(scan.neighbors) : neighborhood(data, point, scan.eps)
  }, [scan, point, data])
  function inspect(index: number) {
    if (frame && step !== undefined) setSelection({ session: frame.sessionId, step, point: index })
  }
  return { scan, data, point, neighbors, inspect }
}

const Context = createContext<ReturnType<typeof useScanModel> | null>(null)

export function Provider({ children, ...props }: PropsWithChildren<SceneProps>) {
  const value = useScanModel(props)
  return <Context.Provider value={value}>{children}</Context.Provider>
}

export function useScan() {
  const value = useContext(Context)
  if (!value) throw new Error('Missing DBSCAN session.')
  return value
}

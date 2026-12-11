import { createContext, useContext, useMemo, useState, type PropsWithChildren } from 'react'
import type { SceneProps } from '../../registry'
import { attentionRow, readForward } from './forward'

export const familyNames = { encoder: 'Encoder self-attention', decoder: 'Decoder self-attention', cross: 'Decoder cross-attention' }
export const stages = { dot: 'Dot products', scale: 'Scale scores', mask: 'Apply mask', softmax: 'Softmax', value: 'Combine values' }
export type Stage = keyof typeof stages

function useSelection({ frame, preset }: SceneProps) {
  const prefixReplay = preset.params?.decoder_mode === 'prefixes'
  const pass = useMemo(() => {
    try { return frame && readForward(frame, prefixReplay) } catch { return null }
  }, [frame, prefixReplay])
  const [family, setFamily] = useState<keyof typeof familyNames>('decoder')
  const [head, setHead] = useState(0)
  const [position, setPosition] = useState<number | null>(null)
  const [stage, setStage] = useState<Stage>('dot')
  const source = pass?.source ?? preset.dataset[0], decoder = pass?.decoder ?? preset.dataset[1]
  const queries = family === 'encoder' ? source : decoder
  const keys = family === 'decoder' ? decoder : source
  const defaultQuery = prefixReplay && family !== 'encoder' ? queries.length - 1 : 1
  const query = Math.min(position ?? defaultQuery, queries.length - 1)
  const data = pass?.attention?.[family], mask = pass?.masks[family]
  const row = useMemo(() => data && mask ? attentionRow(data, mask, head, query) : null, [data, mask, head, query])
  return { pass, source, decoder, queries, keys, family, setFamily, data, mask, head, setHead, query, setPosition,
    stage, setStage, row, prefixReplay }
}

const Context = createContext<ReturnType<typeof useSelection> | null>(null)
export function Provider({ children, ...props }: PropsWithChildren<SceneProps>) {
  const selection = useSelection(props)
  return <Context.Provider value={selection}>{children}</Context.Provider>
}

export function useAttention() {
  const selection = useContext(Context)
  if (!selection) throw new Error('Attention inspection requires the Transformer scene.')
  return selection
}

import { createContext, useContext, useMemo, useState } from 'react'
import type { PropsWithChildren } from 'react'
import type { Frame, SceneProps } from '../../registry'
import { decisionMap, decisionPath } from './regions'
import { positionTree, readTree } from './tree'
import type { CartNode } from './tree'

export function nodeName(node: CartNode) {
  if (node.left === -1) return 'Leaf ' + node.id
  return node.id === 0 ? 'Root node 0' : 'Node ' + node.id
}

export const condition = (node: CartNode) => (node.feature === 0 ? 'x₁' : 'x₂') + ' ≤ ' + node.threshold

interface Selection { frame: Frame; nodeId: number; pointIndex: number | null }

function useCartState({ frame, preset }: SceneProps) {
  const [selection, setSelection] = useState<Selection | null>(null)
  const result = useMemo(() => {
    if (!frame) return null
    try {
      const nodes = readTree(frame)
      const positions = positionTree(nodes)
      return { model: { nodes, positions, map: decisionMap(nodes, preset.dataset) } }
    } catch (error) {
      return { error: error instanceof Error ? error.message : 'Could not read the CART tree.' }
    }
  }, [frame, preset])
  const model = result?.model
  // A depth update keeps the training point, but node IDs belong to a particular fit.
  const pointIndex = selection && selection.frame.sessionId === frame?.sessionId ? selection.pointIndex : null
  const point = pointIndex !== null && model ? model.map.points[pointIndex] : null
  const path = useMemo(() => model && point ? [...decisionPath(model.nodes, point)] : [], [model, point])
  const selected = selection && selection.frame === frame ? model?.nodes[selection.nodeId] : path.at(-1)

  function selectNode(nodeId: number) {
    if (frame) setSelection({ frame, nodeId, pointIndex: path.some(n => n.id === nodeId) ? pointIndex : null })
  }
  function selectPoint(index: number) {
    if (!frame || !model) return
    const leaf = [...decisionPath(model.nodes, model.map.points[index])].at(-1)!
    setSelection({ frame, nodeId: leaf.id, pointIndex: index })
  }
  return { model, error: result?.error, selected, point, pointIndex, path, selectNode, selectPoint,
    clear: () => setSelection(null) }
}

const CartContext = createContext<ReturnType<typeof useCartState> | null>(null)
export function CartProvider({ children, ...props }: PropsWithChildren<SceneProps>) {
  const state = useCartState(props)
  return <CartContext.Provider value={state}>{children}</CartContext.Provider>
}

export function useCart() {
  const state = useContext(CartContext)
  if (!state) throw new Error('The CART scene requires the current tree context.')
  return state
}

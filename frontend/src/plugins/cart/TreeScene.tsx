import { Background, Controls, ReactFlow } from '@xyflow/react'
import type { Edge, Node } from '@xyflow/react'
import type { SceneProps } from '../../registry'
import { condition, nodeName, useCart } from './CartContext'
import DecisionRegions from './DecisionRegions'
import '@xyflow/react/dist/style.css'
import './tree.css'

export { CartProvider as Provider } from './CartContext'

export default function TreeScene({ frame }: SceneProps) {
  const { model, error, selected, point, path, selectNode, clear } = useCart()
  if (error) return <p role="alert">{error}</p>
  if (!frame || !model) return <div className="cart-empty">Chạy mô hình để xem cây phân loại.</div>
  const { nodes, positions, map } = model
  const route = new Set(path.map(n => n.id))
  const edges: Edge[] = []
  for (const node of nodes) {
    if (node.left === -1) continue
    for (const child of [node.left, node.right]) {
      edges.push({ id: node.id + '-' + child, source: String(node.id), target: String(child),
        label: child === node.left ? 'Đúng' : 'Sai', className: route.has(child) ? 'cart-path-edge' : undefined })
    }
  }
  const flowNodes: Node[] = nodes.map(node => {
    const leaf = node.left === -1
    const value = leaf ? 'Lớp ' + node.label : condition(node)
    return {
      id: String(node.id), position: positions[node.id],
      type: leaf ? 'output' : node.id === 0 ? 'input' : 'default',
      className: route.has(node.id) ? 'cart-node cart-path-node' : 'cart-node',
      data: { label: <button type="button" className={'cart-node-face nopan ' + (leaf ? 'cart-leaf' : 'cart-split')}
        aria-pressed={selected === node} onClick={() => selectNode(node.id)}>
        <small>{nodeName(node)}</small><strong>{value}</strong>
      </button> },
    }
  })
  return <div className="cart-scene">
    <div className="cart-tree-panel">
      <h3>Cây phân loại</h3>
      <div className="cart-graph" role="group" aria-label="Cây phân loại CART">
        <ReactFlow key={frame.sessionId + '-' + nodes.length} nodes={flowNodes} edges={edges}
          fitView fitViewOptions={{ padding: 0.22, maxZoom: 1.15 }} minZoom={0.15}
          nodesDraggable={false} nodesConnectable={false} elementsSelectable={false}
          nodesFocusable={false} edgesFocusable={false} deleteKeyCode={null}
          ariaLabelConfig={{ 'controls.zoomIn.ariaLabel': 'Phóng to', 'controls.zoomOut.ariaLabel': 'Thu nhỏ',
            'controls.fitView.ariaLabel': 'Vừa khung cây' }}>
          <Background color="#d1dfd7" gap={18} size={1} />
          <Controls orientation="horizontal" showInteractive={false} />
        </ReactFlow>
      </div>
      <output className="cart-selection" aria-live="polite">
        {selected ? <><strong>{nodeName(selected)}</strong><span>{selected.samples} / {nodes[0].samples} mẫu huấn luyện đi qua</span></> :
          'Chọn một nút để xem vùng của nó, hoặc chọn một điểm để lần theo đường đi.'}
      </output>
      {point && <div className="cart-route">
        <strong>Điểm ({point.x}, {point.y})</strong>
        <div className="cart-route-steps" role="group" aria-label="Đường đi của điểm">
          {path.map((node, i) => <span key={node.id}>{i > 0 && <small>{path[i-1].left === node.id ? 'Đúng' : 'Sai'} → </small>}
            <button type="button" aria-pressed={node === selected} onClick={() => selectNode(node.id)}>{nodeName(node)}</button></span>)}
        </div>
        <span>Nhãn thật {point.label} · Dự đoán lớp {path.at(-1)!.label}</span>
      </div>}
      {selected && <button type="button" className="cart-clear" onClick={clear}>Bỏ chọn</button>}
    </div>
    <DecisionRegions map={map} />
  </div>
}

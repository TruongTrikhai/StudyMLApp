import { CodeLine } from '../../core/lesson/LessonPanel'
import { condition, nodeName, useCart } from './CartContext'

const format = new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 3 }).format

export function GiniDetails() {
  const { model, selected, selectNode } = useCart()
  if (!model) return <p>Chạy mô hình để tính Gini trên các mẫu.</p>
  if (!selected) return <div className="cart-gini"><button type="button" onClick={() => selectNode(0)}>Xem Gini ở nút gốc</button></div>
  const { nodes, map } = model
  const counts = [...map.counts[selected.id]].sort(([a], [b]) => a - b)
  const gini = map.gini[selected.id]
  const left = nodes[selected.left], right = nodes[selected.right]
  const afterSplit = left && right
    ? (left.samples * map.gini[left.id] + right.samples * map.gini[right.id]) / selected.samples : null
  return <div className="cart-gini" aria-live="polite">
    <strong>{nodeName(selected)} · {left ? condition(selected) : 'Dự đoán lớp ' + selected.label}</strong>
    <p>{counts.map(([label, count]) => `Lớp ${label} có ${count} mẫu`).join(' · ')}</p>
    <p>Gini = 1 − {counts.map(([, count]) => `(${count}/${selected.samples})²`).join(' − ')} ≈ <b>{format(gini)}</b></p>
    {afterSplit !== null && <>
      <p className="cart-gini-children">Gini sau chia ≈ {[left, right].map((child, i) => <span key={child.id}>
        {i === 1 && ' + '}({child.samples}/{selected.samples}) × <button type="button"
          aria-label={(i === 0 ? 'Đúng' : 'Sai') + ' → ' + nodeName(child)} title={'Xem Gini tại ' + nodeName(child)}
          onClick={() => selectNode(child.id)}>{format(map.gini[child.id])}</button>
      </span>)} ≈ {format(afterSplit)}</p>
      <p>Mức giảm Gini ≈ <b>{format(gini - afterSplit)}</b></p>
    </>}
  </div>
}

export function CartCode() {
  const { selected, point, path } = useCart()
  const split = selected && selected.left !== -1
  const next = selected && point ? path[path.indexOf(selected) + 1] : undefined
  const label = selected && nodeName(selected)
  return <>
    <ol className="code-lines">
      <CodeLine active={!!split && !point} stepLabel={label}>Chia các mẫu theo phép thử{split ? ' ' + condition(selected) : ' của nút'}.</CodeLine>
      <CodeLine active={!!next && next.id === selected?.left} stepLabel={label}>Nếu tọa độ ≤ ngưỡng, đi sang trái.</CodeLine>
      <CodeLine active={!!next && next.id === selected?.right} stepLabel={label}>Nếu tọa độ &gt; ngưỡng, đi sang phải.</CodeLine>
      <CodeLine active={selected?.left === -1} stepLabel={label}>Tại lá, trả về lớp có nhiều mẫu nhất{selected?.left === -1 ? ' · lớp ' + selected.label : ''}.</CodeLine>
    </ol>
    {split && point && <p>{nodeName(selected)} kiểm tra {condition(selected)} với tọa độ {selected.feature === 0 ? point.x : point.y}. Kết quả {next?.id === selected.left ? 'đúng' : 'sai'}.</p>}
  </>
}

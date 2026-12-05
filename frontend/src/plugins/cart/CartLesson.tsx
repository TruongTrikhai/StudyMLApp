import { CodeLine } from '../../core/lesson/LessonPanel'
import { condition, nodeName, useCart } from './CartContext'

const format = new Intl.NumberFormat('en-US', { maximumFractionDigits: 3 }).format

export function GiniDetails() {
  const { model, selected, selectNode } = useCart()
  if (!model) return <p>Run the model to calculate Gini impurity for the samples.</p>
  if (!selected) return <div className="cart-gini"><button type="button" onClick={() => selectNode(0)}>Show Gini impurity at the root</button></div>
  const { nodes, map } = model
  const counts = [...map.counts[selected.id]].sort(([a], [b]) => a - b)
  const gini = map.gini[selected.id]
  const left = nodes[selected.left], right = nodes[selected.right]
  const afterSplit = left && right
    ? (left.samples * map.gini[left.id] + right.samples * map.gini[right.id]) / selected.samples : null
  return <div className="cart-gini" aria-live="polite">
    <strong>{nodeName(selected)} · {left ? condition(selected) : 'Predicted class ' + selected.label}</strong>
    <p>{counts.map(([label, count]) => `Class ${label} has ${count} ${count === 1 ? "sample" : "samples"}`).join(' · ')}</p>
    <p>Gini = 1 − {counts.map(([, count]) => `(${count}/${selected.samples})²`).join(' − ')} ≈ <b>{format(gini)}</b></p>
    {afterSplit !== null && <>
      <p className="cart-gini-children">Gini after splitting ≈ {[left, right].map((child, i) => <span key={child.id}>
        {i === 1 && ' + '}({child.samples}/{selected.samples}) × <button type="button"
          aria-label={(i === 0 ? 'True' : 'False') + ' → ' + nodeName(child)} title={'Show Gini impurity at ' + nodeName(child)}
          onClick={() => selectNode(child.id)}>{format(map.gini[child.id])}</button>
      </span>)} ≈ {format(afterSplit)}</p>
      <p>Gini decrease ≈ <b>{format(gini - afterSplit)}</b></p>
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
      <CodeLine active={!!split && !point} stepLabel={label}>Split the samples using the test{split ? ' ' + condition(selected) : ' at this node'}.</CodeLine>
      <CodeLine active={!!next && next.id === selected?.left} stepLabel={label}>If the coordinate is ≤ the threshold, go left.</CodeLine>
      <CodeLine active={!!next && next.id === selected?.right} stepLabel={label}>If the coordinate is &gt; the threshold, go right.</CodeLine>
      <CodeLine active={selected?.left === -1} stepLabel={label}>At a leaf, return the most frequent class{selected?.left === -1 ? ' · class ' + selected.label : ''}.</CodeLine>
    </ol>
    {split && point && <p>{nodeName(selected)} tests {condition(selected)} using coordinate {selected.feature === 0 ? point.x : point.y}. Result {next?.id === selected.left ? 'true' : 'false'}.</p>}
  </>
}

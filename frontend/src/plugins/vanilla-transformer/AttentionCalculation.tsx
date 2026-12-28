import type { ReactNode } from 'react'
import { familyNames, stages, useAttention, type Stage } from './AttentionContext'
import { tokenLabel } from './forward'

const sources = {
  encoder: 'Q, K and V come from encoder input embeddings with positional encoding.',
  decoder: 'Q, K and V come from decoder input embeddings with positional encoding.',
  cross: 'Q comes from decoder states after self-attention. K and V come from encoder memory.',
}
const orderedStages = Object.keys(stages) as Stage[]

function vector(values: Float32Array | number[]) {
  return '[' + Array.from(values, n => n === -Infinity ? '−∞' : n.toFixed(4)).join(', ') + ']'
}

export function NumberCell({ value, digits = 6 }: { value: number; digits?: number }) {
  return <td title={String(value)}>{value === -Infinity ? '−∞' : value.toFixed(digits)}</td>
}

function SelectionCaption() {
  const { family, head, query, queries } = useAttention()
  return <p>{familyNames[family]} · Head {head} · Query {tokenLabel(queries[query], query)}<br />{sources[family]}</p>
}

export function FormulaLesson({ children }: { children: ReactNode }) {
  const { stage, setStage, row } = useAttention()
  const result = row && { dot: row.dots, scale: row.scaled, mask: row.masked, softmax: row.computed, value: row.output }[stage]
  return <section className="attention-formula" aria-label="Attention formula">
    <label>Formula step <select value={stage} onChange={e => setStage(e.target.value as Stage)}>
      {orderedStages.map((s, index) => <option key={s} value={s}>{index + 1}. {stages[s]}</option>)}
    </select></label>
    {children}
    {result && <><SelectionCaption /><p>{stage === 'value' ? 'Head output' : 'Result row'} <output>{vector(result)}</output></p></>}
  </section>
}

export function StepFormula({ stage, children }: { stage: Stage; children: ReactNode }) {
  return useAttention().stage === stage ? <div className="attention-equation">{children}</div> : null
}

export function AttentionCalculation() {
  const { data, keys, head, row, stage, setStage } = useAttention()
  if (!row || !data) return null
  const coordinates = Array.from({ length: data.headWidth }, (_, i) => i)
  const headings: Record<Stage, string[]> = {
    dot: ['Key vector', 'Dot product'],
    scale: ['Dot product', 'Scaled score'],
    mask: ['Scaled score', 'Mask', 'Masked score'],
    softmax: ['Masked score', 'Shifted exponential', 'Weight'],
    value: ['Weight', 'Value vector', ...coordinates.map(d => 'α × v[' + d + ']')],
  }
  const cells = (key: number) => {
    const start = (head * keys.length + key) * data.headWidth
    const end = start + data.headWidth
    switch (stage) {
      case 'dot': return <><td>{vector(data.k.subarray(start, end))}</td><NumberCell value={row.dots[key]} /></>
      case 'scale': return <><NumberCell value={row.dots[key]} /><NumberCell value={row.scaled[key]} /></>
      case 'mask': return <><NumberCell value={row.scaled[key]} />
        <td>{row.masked[key] === -Infinity ? 'Blocked' : 'Open'}</td><NumberCell value={row.masked[key]} /></>
      case 'softmax': return <><NumberCell value={row.masked[key]} />
        <NumberCell value={row.numerators[key]} /><NumberCell value={row.computed[key]} /></>
      case 'value': return <><NumberCell value={row.computed[key]} /><td>{vector(data.v.subarray(start, end))}</td>
        {row.contributions[key].map((n, d) => <NumberCell key={d} value={n} />)}</>
    }
  }
  return <section className="attention-calculation" aria-label="Attention calculation">
    <h4>Attention calculation</h4>
    <div role="group" aria-label="Calculation steps" className="attention-stages">
      {orderedStages.map((s, i) => <button type="button" key={s} aria-pressed={s === stage}
        onClick={() => setStage(s)}>{i + 1}. {stages[s]}</button>)}
    </div>
    <SelectionCaption />
    {stage === 'dot' && <p>Query vector <strong>{vector(row.queryVector)}</strong></p>}
    {stage === 'scale' && <p>Divide each dot product by √{data.headWidth} = {row.divisor}.</p>}
    {stage === 'softmax' && <p>Subtract the largest open score ({row.max.toFixed(6)}), exponentiate and divide by the sum ({row.denominator.toFixed(6)}).</p>}
    <div className="transformer-table"><table aria-label={stages[stage] + ' calculation'}>
      <thead><tr><th scope="col">Key token</th>
        {headings[stage].map(label => <th key={label} scope="col">{label}</th>)}
      </tr></thead>
      <tbody>{keys.map((id, i) => <tr key={i}><th scope="row">{tokenLabel(id, i)}</th>{cells(i)}</tr>)}</tbody>
      {stage === 'softmax' && <tfoot><tr><th scope="row" colSpan={3}>Row sum</th><NumberCell value={row.computedSum} /></tr></tfoot>}
      {stage === 'value' && <tfoot><tr><th scope="row" colSpan={3}>Head output</th>
        {row.output.map((n, d) => <NumberCell key={d} value={n} />)}</tr></tfoot>}
    </table></div>
  </section>
}

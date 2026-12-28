import { tokenLabel, type HeadAttention } from './forward'
import { useAttention } from './AttentionContext'
import { AttentionCalculation, NumberCell } from './AttentionCalculation'
import AttentionMap from './AttentionMap'

function CausalCheck({ data, head }: { data: HeadAttention; head: number }) {
  const { weights, queryCount, keyCount } = data
  if (keyCount === 1) return <p>This prefix has one token and no future keys.</p>
  let largest = 0
  for (let row = 0; row < queryCount; row++) {
    const offset = (head * queryCount + row) * keyCount
    for (let key = row + 1; key < keyCount; key++) largest = Math.max(largest, Math.abs(weights[offset + key]))
  }
  const count = keyCount * (keyCount - 1) / 2
  return <p role={largest === 0 ? 'status' : 'alert'}>Head {head} · Maximum absolute weight on future keys
    {' '}<strong>{largest}</strong> across {count} {count === 1 ? 'position' : 'positions'}.</p>
}

export default function AttentionInspector() {
  const { data, mask, queries, keys, family, head, setHead, query, setPosition, row } = useAttention()
  if (!data || !mask) return null
  return <section className="attention-heads" aria-label="Attention by head">
    <h4>Attention by head</h4>
    <div className="attention-controls">
      <label>Head <select value={head} onChange={event => setHead(Number(event.target.value))}>
        {Array.from({ length: data.heads }, (_, i) => <option key={i} value={i}>{i}</option>)}
      </select></label>
      <label>Query token <select value={query} onChange={event => setPosition(Number(event.target.value))}>
        {queries.map((id, i) => <option key={i} value={i}>{tokenLabel(id, i)}</option>)}
      </select></label>
    </div>
    {family === 'decoder' && <CausalCheck data={data} head={head} />}
    {row ? <>
      <AttentionMap data={data} mask={mask} queries={queries} keys={keys} family={family}
        head={head} query={query} onQuery={setPosition} weights={row.recorded} />
      <AttentionCalculation />
      <div className="transformer-table"><table aria-label="Attention weights for selected query">
        <thead><tr><th scope="col">Key token</th><th scope="col">Mask</th>
          <th scope="col">PyTorch</th><th scope="col">From Q and K</th></tr></thead>
        <tbody>{keys.map((id, i) => {
          const blocked = mask[query * keys.length + i] === 1
          return <tr key={i}><th scope="row">{tokenLabel(id, i)}</th>
            <td className={blocked ? 'blocked' : 'open'}>{blocked ? 'Blocked' : 'Open'}</td>
            <NumberCell value={row.recorded[i]} /><NumberCell value={row.computed[i]} />
          </tr>
        })}</tbody>
        <tfoot><tr><th scope="row" colSpan={2}>Row sum</th>
          <NumberCell value={row.recordedSum} digits={8} /><NumberCell value={row.computedSum} digits={8} /></tr></tfoot>
      </table></div>
      <p role={row.matches ? 'status' : 'alert'}>{row.matches ? 'Row matches PyTorch.' : 'Row check failed.'}
        {' '}Maximum weight difference {row.maxError.toExponential(2)} (tolerance 1e-6).</p>
    </> : <p>All keys are blocked for this query.</p>}
    <details><summary>Projected Q, K and V</summary>
      {(['q', 'k', 'v'] as const).map(name => {
        const tokens = name === 'q' ? queries : keys
        const label = name.toUpperCase()
        return <div key={name} className="transformer-table"><table aria-label={label + ' projection'}>
          <caption>{label} · {tokens.length} × {data.headWidth}</caption>
          <thead><tr><th scope="col">Token</th>
            {Array.from({ length: data.headWidth }, (_, i) => <th key={i} scope="col">{i}</th>)}
          </tr></thead>
          <tbody>{tokens.map((id, i) => {
            const offset = (head * tokens.length + i) * data.headWidth
            return <tr key={i}><th scope="row">{tokenLabel(id, i)}</th>
              {Array.from(data[name].subarray(offset, offset + data.headWidth), (value, d) => <NumberCell key={d} value={value} />)}
            </tr>
          })}</tbody>
        </table></div>
      })}
    </details>
  </section>
}

import { memo } from 'react'
import BeamCanvas from './BeamCanvas'
import { tokenLabel, type HeadAttention } from './forward'

interface Props {
  data: HeadAttention
  mask: Uint8Array
  queries: number[]
  keys: number[]
  family: 'encoder' | 'decoder' | 'cross'
  head: number
  query: number
  onQuery: (index: number) => void
  weights: number[]
}

export default memo(function AttentionMap({ data, mask, queries, keys, family, head, query, onQuery, weights }: Props) {
  const blocked = mask.subarray(query * keys.length, (query + 1) * keys.length)
  const peak = Math.max(0, ...weights.filter((_, i) => !blocked[i]))
  const isPeak = (i: number) => !blocked[i] && peak > 0 && weights[i] === peak
  const strongest = keys.flatMap((id, i) => isPeak(i) ? [tokenLabel(id, i)] : [])
  const querySide = family === 'encoder' ? 'Encoder' : 'Decoder'
  const keySide = family === 'decoder' ? 'Decoder' : 'Encoder'
  const headOffset = head * queries.length * keys.length
  return <>
    <figure className="attention-map" aria-label="Token attention beams">
      <div className="attention-rails">
        <span>{querySide} query</span><span>{keySide} key</span>
      </div>
      <div className="attention-links" style={{ height: Math.max(queries.length, keys.length) * 38 }}>
        <div className="attention-tokens" role="group" aria-label="Select a query token">
          {queries.map((id, i) => <button key={i} type="button" aria-pressed={i === query}
            onClick={() => onQuery(i)}>{tokenLabel(id, i)}</button>)}
        </div>
        <BeamCanvas query={query} queryCount={queries.length} weights={weights} blocked={blocked} />
        <ol className="attention-tokens" aria-label="Key tokens">
          {keys.map((id, i) => <li key={i} className={isPeak(i) ? 'peak' : blocked[i] ? 'masked' : ''}>
            {tokenLabel(id, i)}</li>)}
        </ol>
      </div>
      <figcaption>Beam width shows PyTorch weight. {strongest.length > 0 &&
        <>Strongest {strongest.length === 1 ? 'key' : 'keys'} <strong>{strongest.join(', ')}</strong> ({peak.toFixed(6)}).</>}
      </figcaption>
    </figure>
    <div className="transformer-table attention-matrix"><table aria-label="Attention weight matrix">
      <caption>Attention weights · head {head}</caption>
      <thead><tr><th scope="col">Query ↓ / Key →</th>
        {keys.map((id, i) => <th scope="col" key={i}>{tokenLabel(id, i)}</th>)}
      </tr></thead>
      <tbody>{queries.map((id, r) => <tr key={r} aria-current={r === query ? 'true' : undefined}>
        <th scope="row">{tokenLabel(id, r)}</th>
        {keys.map((_, k) => {
          const cell = r * keys.length + k
          const value = data.weights[headOffset + cell]
          return <td key={k} title={String(value)} className={mask[cell] ? 'blocked' : undefined}>
            {r === query && isPeak(k) ? <strong>{value.toFixed(6)}</strong> : value.toFixed(6)}
          </td>
        })}
      </tr>)}</tbody>
    </table></div>
  </>
})

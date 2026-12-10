import { useMemo, useState } from 'react'
import type { SceneProps } from '../../registry'
import reference from '../../../../tests/fixtures/transformer-reference.json'
import { readForward } from './forward'
import './forward.css'

const maskNames = { encoder: 'Encoder self-attention', decoder: 'Decoder self-attention', cross: 'Decoder cross-attention' }
const outputNames = { logits: 'Decoder logits', encoder_memory: 'Encoder memory', decoder_hidden: 'Decoder hidden states' }
const token = (id: number) => reference.vocabulary[id]

function Tokens({ label, ids }: { label: string; ids: number[] }) {
  return <div><h4>{label}</h4><ol className="transformer-tokens" aria-label={label}>
    {ids.map((id, i) => <li key={i}>{token(id)} <small>ID {id}</small></li>)}
  </ol></div>
}

export default function TransformerForward({ preset, frame }: SceneProps) {
  const [mask, setMask] = useState<keyof typeof maskNames>('decoder')
  const [output, setOutput] = useState<keyof typeof outputNames>('logits')
  const pass = useMemo(() => {
    try { return frame && readForward(frame) } catch { return null }
  }, [frame])
  if (frame && !pass) return <p role="alert">The Transformer result is incomplete.</p>
  const source = pass?.source ?? preset.dataset[0], decoder = pass?.decoder ?? preset.dataset[1]
  const query = mask === 'encoder' ? source : decoder
  const keys = mask === 'decoder' ? decoder : source
  const outputRows = output === 'encoder_memory' ? source : decoder
  const config = reference.config
  const columns = output === 'logits' ? reference.vocabulary : Array.from({ length: config.width }, (_, i) => String(i))
  return <section className="transformer-forward" aria-label="Transformer forward pass">
    <h3>Encoder–decoder example</h3>
    <p>{config.encoder_layers} encoder layer · {config.decoder_layers} decoder layer · {config.heads} heads · width {config.width}
      <br />Feedforward width {config.feedforward_width} · seed {preset.seed} · CPU float32</p>
    <Tokens label="Encoder input" ids={source} />
    <Tokens label="Decoder input" ids={decoder} />
    {!pass ? <p>Run the model to inspect its masks and next-token scores.</p> : <>
      <h4>Attention masks</h4>
      <label>Mask <select value={mask} onChange={e => setMask(e.target.value as keyof typeof maskNames)}>
        {Object.entries(maskNames).map(([key, name]) => <option value={key} key={key}>{name}</option>)}
      </select></label>
      <div className="transformer-table"><table aria-label={maskNames[mask] + ' mask'}>
        <thead><tr><th scope="col">Query ↓ / Key →</th>{keys.map((id, i) => <th scope="col" key={i}>{token(id)}</th>)}</tr></thead>
        <tbody>{query.map((id, row) => <tr key={row}><th scope="row">{token(id)}</th>
          {keys.map((_, col) => {
            const blocked = pass.masks[mask][row * keys.length + col] === 1
            return <td key={col} className={blocked ? 'blocked' : 'open'}>{blocked ? 'Blocked' : 'Open'}</td>
          })}</tr>)}</tbody>
      </table></div>
      <h4>Forward outputs</h4>
      <label>Output matrix <select value={output} onChange={e => setOutput(e.target.value as keyof typeof outputNames)}>
        {Object.entries(outputNames).map(([key, name]) => <option value={key} key={key}>{name}</option>)}
      </select></label>
      <div className="transformer-table"><table aria-label={outputNames[output]}>
        <thead><tr><th scope="col">Token</th>{columns.map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead>
        <tbody>{outputRows.map((id, row) => <tr key={row}><th scope="row">{token(id)}</th>
          {columns.map((label, col) => {
            const value = pass.outputs[output][row * columns.length + col]
            return <td key={label} title={String(value)}>{value.toFixed(4)}</td>
          })}</tr>)}</tbody>
      </table></div>
      <p role={pass.matches ? 'status' : 'alert'}>{pass.matches
        ? 'Token IDs, masks and outputs match the CPU reference.' : 'The run differs from the saved CPU reference.'}
        {pass.maxError !== null && <> Maximum absolute output difference {pass.maxError.toExponential(2)} (tolerance {reference.absolute_tolerance}).</>}
      </p>
    </>}
  </section>
}

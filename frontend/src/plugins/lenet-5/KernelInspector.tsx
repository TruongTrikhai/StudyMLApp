import { useState } from 'react'
import InputImage from './InputImage'
import { inspectCell, type Convolution } from './convolution'

const format = (v: number) => Number(v.toPrecision(9)).toString()

function Matrix({ title, values }: { title: string; values: ArrayLike<number> }) {
  return <table className="kernel-matrix" aria-label={title}>
    <caption>{title}</caption>
    <tbody>{Array.from({ length: 5 }, (_, y) => <tr key={y}>
      {Array.from({ length: 5 }, (_, x) => {
        const value = values[y * 5 + x]
        return <td key={x} title={String(value)}>{value.toFixed(3)}</td>
      })}
    </tr>)}</tbody>
  </table>
}

export default function KernelInspector({ conv, name, channel, row, col, rows }: {
  conv: Convolution; name: string; channel: number; row: number; col: number; rows: number[][]
}) {
  const [inputChannel, setInputChannel] = useState(0)
  const { slices, sum, bias, reconstructed, reference } = inspectCell(conv, channel, row, col)
  const selected = slices[inputChannel]
  // pool1 has a 6-pixel receptive field with stride 2. Five adjacent pool1 cells cover 14 pixels.
  const second = name === 'conv2', stride = second ? 2 : 1
  return <section className="kernel-inspector" aria-label="Sliding kernel">
    <h3>Sliding kernel</h3>
    <InputImage rows={rows} footprint={{ row: row * stride, col: col * stride, size: second ? 14 : 5 }} />
    {second && <label>Input channel <select value={inputChannel} onChange={e => setInputChannel(Number(e.target.value))}>
      {slices.map((_, i) => <option key={i} value={i}>{i}</option>)}
    </select></label>}
    <p>{second ? 'pool1' : 'Normalized input'} patch · Rows {row}–{row + 4}, columns {col}–{col + 4}.
      {' '}Multiply matching cells, then add their products.</p>
    <div className="kernel-matrices">
      <Matrix title="Input patch" values={selected.patch} />
      <Matrix title="Kernel weights" values={selected.weights} />
    </div>
    <p>Cells are rounded to three decimals. Totals use the full float32 values.</p>
    <dl className="kernel-values">
      {second && <div><dt>Input channel {inputChannel} contribution</dt><dd>{format(selected.sum)}</dd></div>}
      <div><dt>Sum of {conv.channels * 25} products</dt><dd>{format(sum)}</dd></div>
      <div><dt>Bias for output channel {channel}</dt><dd>{format(bias)}</dd></div>
      <div><dt>Sum + bias</dt><dd>{format(reconstructed)}</dd></div>
      <div><dt>PyTorch before ReLU</dt><dd>{format(reference)}</dd></div>
      <div><dt>Absolute difference</dt><dd>{format(Math.abs(reconstructed - reference))}</dd></div>
    </dl>
  </section>
}

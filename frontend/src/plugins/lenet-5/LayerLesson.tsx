import type { ReactNode } from 'react'
import { CodeLine } from '../../core/lesson/LessonPanel'
import { spatialLayers, useLeNet } from './LeNetContext'

export function LayerEquation({ family, children }: { family: 'conv' | 'relu' | 'pool'; children: ReactNode }) {
  const { name } = useLeNet()
  return name.startsWith(family) ? <div className="lenet-equation">{children}</div> : null
}

export function PoolWindow() {
  const { pass, name, sourceName, cell, channel } = useLeNet()
  const upstream = name === 'pool1' ? 'conv1' : 'conv2'
  const conv = pass?.maps.find(layer => layer.name === upstream)?.convolution
  if (!cell || !conv) return null
  const row = 2 * cell.row, col = 2 * cell.col
  const first = (channel * conv.height + row) * conv.width + col
  const values = [first, first + 1, first + conv.width, first + conv.width + 1]
    .map(index => Math.max(0, conv.preactivation[index]))
  const rounded = (n: number) => Number(n.toFixed(5))
  return <p aria-label="Pooling window">{sourceName} rows {row}–{row + 1}, columns {col}–{col + 1}
    <br />max({values.map(rounded).join(', ')}) ≈ {rounded(Math.max(...values))}</p>
}

export function LayerLesson({ children }: { children: ReactNode }) {
  const { pass, imageName, layerIndex, selectLayer, name, operation, shape, sourceName, inputShape, channel, cell } = useLeNet()
  const observed = pass?.layers.find(layer => layer.name === name)
  const source = pass?.layers.find(layer => layer.name === sourceName)?.shape ?? inputShape
  const output = observed?.shape ?? shape
  const pooling = name.startsWith('pool')
  const kernel = pooling ? 2 : 5
  const stride = pooling ? 2 : 1
  return <section className="lenet-layer-lesson" aria-label="Selected layer lesson">
    <div className="lenet-layer-list" role="group" aria-label="Lesson layers">
      {spatialLayers.map(([layer], i) => <button type="button" key={layer} className="lenet-layer-choice"
        aria-pressed={i === layerIndex} onClick={() => selectLayer(i)}>{layer}</button>)}
    </div>
    <h4>{name} · {operation}</h4>
    {children}
    <p>{name.startsWith('relu') ? 'ReLU keeps both spatial dimensions and the channel count.'
      : `Each output side has ⌊(${source[2]} − ${kernel}) / ${stride}⌋ + 1 = ${Math.floor((source[2] - kernel) / stride) + 1} cells.`}</p>
    <dl>
      <div><dt>Input · {sourceName}</dt><dd>{source.join(' × ')}</dd></div>
      <div><dt>{observed ? 'PyTorch output' : 'Expected output'}</dt><dd>{output.join(' × ')}</dd></div>
    </dl>
    {cell && <p className="lenet-lesson-cell">{imageName} · Channel {channel}, row {cell.row}, column {cell.col}
      <br />PyTorch value <output>{Number(cell.value.toPrecision(8))}</output></p>}
  </section>
}

export function LayerCode() {
  const { layerIndex } = useLeNet()
  return <ol className="code-lines">
    <li>Pad and normalize the grayscale image.</li>
    {spatialLayers.map(([name, operation], i) => <CodeLine key={name} active={i === layerIndex} stepLabel="Selected layer">
      {name} · {operation}
    </CodeLine>)}
    <li>Flatten the 16 maps and apply the dense layers to obtain ten logits.</li>
  </ol>
}

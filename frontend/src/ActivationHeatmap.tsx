import { useEffect, useMemo, useRef, useState } from 'react'
import type { DecodedTensor } from './core/protocol/protocol'
import { mountTensorScene, tensorRange } from './core/scene/tensorScene'
import type { ValueRange } from './core/scene/tensorScene'

export interface Activation { name: string; call: number; activation: DecodedTensor }

function scaleLabel(value: number) {
  return Number.isInteger(value) && Math.abs(value) < 10000 ? String(value) : value.toPrecision(4)
}

export function TensorHeatmap({ activation, name, channel, range, scale, markedCell, onPickCell }: {
  activation: DecodedTensor; name: string; channel: number; range: ValueRange | null; scale: 'Layer' | 'Shared'
  markedCell?: [number, number]
  onPickCell?: (row: number, col: number) => void
}) {
  const host = useRef<HTMLDivElement>(null)
  const scene = useRef<ReturnType<typeof mountTensorScene> | null>(null)
  const [error, setError] = useState('')
  const [height, width] = activation.shape.slice(-2)
  useEffect(() => {
    try {
      scene.current = mountTensorScene(host.current!)
    } catch {
      setError('The activation heatmap requires WebGL 2.')
    }
    return () => { scene.current?.dispose(); scene.current = null }
  }, [])
  useEffect(() => {
    if (!scene.current) return
    try {
      if (!range) throw new Error('The activation heatmap needs finite values.')
      scene.current.draw(activation, channel, range, `${name} activation heatmap, channel ${channel}, ${height} rows by ${width} columns`)
      setError('')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not draw the tensor.')
    }
  }, [activation, channel, range, name, height, width])

  return <>
    <p>{height} {height === 1 ? 'row' : 'rows'} × {width} {width === 1 ? 'column' : 'columns'} · Row 0 is at the top.</p>
    <div className="heatmap-plane" hidden={!!error} style={{ maxWidth: `min(24rem, ${16 * width / height}rem)`, cursor: onPickCell && 'crosshair' }}
      onClick={onPickCell && (event => {
        const box = event.currentTarget.getBoundingClientRect()
        const row = Math.floor((event.clientY - box.top) * height / box.height)
        const col = Math.floor((event.clientX - box.left) * width / box.width)
        onPickCell(Math.max(0, Math.min(height - 1, row)), Math.max(0, Math.min(width - 1, col)))
      })}>
      <div ref={host} />
      {markedCell && <span className="heatmap-cell-marker" aria-hidden="true" style={{
        top: `${100 * markedCell[0] / height}%`, left: `${100 * markedCell[1] / width}%`,
        width: `${100 / width}%`, height: `${100 / height}%`,
      }} />}
    </div>
    {error ? <p role="alert">{error}</p> : range && <div className="heatmap-scale" role="group" aria-label={scale + ' activation scale'}>
      <small>{scale} scale</small><span title={String(range[0])}>{scaleLabel(range[0])}</span>
      <i aria-hidden="true" className={range[0] === range[1] ? 'constant' : undefined} />
      <span title={String(range[1])}>{scaleLabel(range[1])}</span>
    </div>}
  </>
}

export default function ActivationHeatmap({ layers, selectedLayer }: { layers: Activation[]; selectedLayer?: number }) {
  const [localLayer, setLocalLayer] = useState(0)
  const selected = selectedLayer ?? localLayer
  const [channel, setChannel] = useState(0)
  const { activation, name } = layers[selected]
  const channels = activation.shape.length === 3 ? activation.shape[0] : 1
  const range = useMemo<ValueRange | null>(() => {
    try {
      const ranges = layers.map(layer => tensorRange(layer.activation))
      return [Math.min(...ranges.map(r => r[0])), Math.max(...ranges.map(r => r[1]))]
    } catch {
      return null
    }
  }, [layers])
  return <figure className="activation-heatmap">
    <figcaption>Activation heatmap</figcaption>
    {(selectedLayer === undefined || channels > 1) && <div className="heatmap-controls">
      {selectedLayer === undefined && <label>Activation layer <select value={selected} onChange={e => { setLocalLayer(Number(e.target.value)); setChannel(0) }}>
        {layers.map((layer, i) => <option key={layer.activation.tensorId} value={i}>{layer.name} · call {layer.call}</option>)}
      </select></label>}
      {channels > 1 && <label>Channel <select value={channel} onChange={e => setChannel(Number(e.target.value))}>
        {Array.from({ length: channels }, (_, i) => <option key={i} value={i}>{i}</option>)}
      </select></label>}
    </div>}
    <TensorHeatmap activation={activation} name={name} channel={channel} range={range} scale="Shared" />
  </figure>
}

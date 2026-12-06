import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { LiveSession } from './core/session/liveSession'
import type { DecodedTensor } from './core/protocol/protocol'
import type { Frame } from './registry'

const ActivationHeatmap = lazy(() => import('./ActivationHeatmap'))
type Layer = { name: string; module: string; call: number; activation: DecodedTensor }
type Report = { version: string; device: string; deviceName: string; inputShape: number[]; layers: Layer[] }

function readReport(frame: Frame): Report {
  const descriptor = frame.tensors.find(tensor => tensor.tensorId === 0)
  if (descriptor?.dtype !== 'u8') throw new Error('Missing PyTorch run information.')
  const info = JSON.parse(new TextDecoder().decode(descriptor.values))
  if (typeof info.version !== 'string' || typeof info.device !== 'string' || typeof info.device_name !== 'string'
    || !Array.isArray(info.input_shape) || !Array.isArray(info.layers) || !info.layers.length) {
    throw new Error('Invalid PyTorch run information.')
  }
  const layers = info.layers.map((layer: { name: string; module: string; call: number; tensor_id: number }) => {
    const activation = frame.tensors.find(tensor => tensor.tensorId === layer.tensor_id)
    if (!activation || activation.tensorId === 0 || (activation.dtype === 'u8' && !activation.minmax)
      || ![2, 3].includes(activation.shape.length) || activation.shape.some(size => size === 0)
      || typeof layer.name !== 'string' || typeof layer.module !== 'string'
      || !Number.isInteger(layer.call) || layer.call < 1) throw new Error('Missing PyTorch layer data.')
    return { name: layer.name, module: layer.module, call: layer.call, activation }
  })
  return { version: info.version, device: info.device, deviceName: info.device_name, inputShape: info.input_shape, layers }
}

export function TorchProbe() {
  const session = useRef<LiveSession | null>(null)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [report, setReport] = useState<Report | null>(null)

  useEffect(() => () => session.current?.close(), [])

  function run() {
    session.current?.close()
    setBusy(true)
    setReport(null)
    setMessage('Running the sample network…')
    const probe = new LiveSession('torch-probe', [[2, 1], [-1, 3]], (state, detail) => {
      if (state === 'error' || state === 'done') {
        if (state === 'error') setReport(null)
        setMessage(state === 'error' ? detail ?? 'Could not run PyTorch.' : 'Forward pass complete.')
        setBusy(false)
        session.current?.close()
      }
    }, frame => setReport(readReport(frame)))
    session.current = probe
    probe.start({ activation_encoding: 'u8' })
  }

  return (
    <section className="sample-session" aria-labelledby="torch-title">
      <h2 id="torch-title">PyTorch device and layers</h2>
      <div className="sample-body">
        <p>Run two points through the sample network to see the compute device and the output shape of each layer.</p>
        <div role="status">{message}</div>
        {report && <>
          <p>PyTorch {report.version} · Device <strong>{report.device}</strong>
            {report.device.startsWith('cuda') && <> · {report.deviceName}</>} · Input {report.inputShape.join(' × ')}</p>
          <table className="torch-layers" aria-label="Layers in execution order">
            <thead><tr><th>Layer</th><th>Type</th><th>Output shape</th><th>Call</th></tr></thead>
            <tbody>{report.layers.map(layer => <tr key={layer.name + '/' + layer.call}>
              <th scope="row">{layer.name}</th><td>{layer.module}</td>
              <td>{layer.activation.shape.join(' × ')}</td><td>{layer.call}</td>
            </tr>)}</tbody>
          </table>
          <Suspense fallback={<p>Loading the activation heatmap…</p>}><ActivationHeatmap layers={report.layers} /></Suspense>
        </>}
      </div>
      <footer><button onClick={run} disabled={busy}>Check PyTorch</button></footer>
    </section>
  )
}

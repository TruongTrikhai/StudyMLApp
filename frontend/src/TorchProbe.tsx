import { useEffect, useRef, useState } from 'react'
import { LiveSession } from './core/session/liveSession'
import type { Frame } from './registry'

type Layer = { name: string; module: string; call: number; shape: number[] }
type Report = { version: string; device: string; deviceName: string; inputShape: number[]; layers: Layer[] }

function readReport(frame: Frame): Report {
  const descriptor = frame.tensors.find(tensor => tensor.tensorId === 0)
  if (descriptor?.dtype !== 'u8') throw new Error('Thiếu thông tin lượt chạy PyTorch.')
  const info = JSON.parse(new TextDecoder().decode(descriptor.values))
  if (typeof info.version !== 'string' || typeof info.device !== 'string' || typeof info.device_name !== 'string'
    || !Array.isArray(info.input_shape) || !Array.isArray(info.layers) || !info.layers.length) {
    throw new Error('Thông tin lượt chạy PyTorch không hợp lệ.')
  }
  const layers = info.layers.map((layer: { name: string; module: string; call: number; tensor_id: number }) => {
    const activation = frame.tensors.find(tensor => tensor.tensorId === layer.tensor_id)
    if (activation?.dtype !== 'f32' || typeof layer.name !== 'string' || typeof layer.module !== 'string'
      || !Number.isInteger(layer.call) || layer.call < 1) throw new Error('Thiếu dữ liệu của lớp PyTorch.')
    return { name: layer.name, module: layer.module, call: layer.call, shape: activation.shape }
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
    setMessage('Đang chạy mạng mẫu…')
    const probe = new LiveSession('torch-probe', [[2, 1], [-1, 3]], (state, detail) => {
      if (state === 'error' || state === 'done') {
        if (state === 'error') setReport(null)
        setMessage(state === 'error' ? detail ?? 'Không thể chạy PyTorch.' : 'Đã chạy xong một lượt.')
        setBusy(false)
        session.current?.close()
      }
    }, frame => setReport(readReport(frame)))
    session.current = probe
    probe.start({})
  }

  return (
    <section className="sample-session" aria-labelledby="torch-title">
      <h2 id="torch-title">Thiết bị và lớp PyTorch</h2>
      <div className="sample-body">
        <p>Chạy hai điểm qua mạng mẫu để xem thiết bị tính toán và kích thước đầu ra của từng lớp.</p>
        <div role="status">{message}</div>
        {report && <>
          <p>PyTorch {report.version} · Thiết bị <strong>{report.device}</strong>
            {report.device.startsWith('cuda') && <> · {report.deviceName}</>} · Đầu vào {report.inputShape.join(' × ')}</p>
          <table className="torch-layers" aria-label="Các lớp theo thứ tự thực thi">
            <thead><tr><th>Lớp</th><th>Loại</th><th>Kích thước đầu ra</th><th>Lần gọi</th></tr></thead>
            <tbody>{report.layers.map(layer => <tr key={layer.name + '/' + layer.call}>
              <th scope="row">{layer.name}</th><td>{layer.module}</td>
              <td>{layer.shape.join(' × ')}</td><td>{layer.call}</td>
            </tr>)}</tbody>
          </table>
        </>}
      </div>
      <footer><button onClick={run} disabled={busy}>Kiểm tra PyTorch</button></footer>
    </section>
  )
}

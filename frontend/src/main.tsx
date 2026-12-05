import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { SampleSession } from './SampleSession'
import { TorchProbe } from './TorchProbe'
import { PluginStudio } from './PluginStudio'
import './studio.css'

type Connection = 'checking' | 'online' | 'offline'

const statusText: Record<Connection, string> = {
  checking: 'Đang kiểm tra',
  online: 'Đã kết nối',
  offline: 'Mất kết nối',
}

function Studio() {
  const [connection, setConnection] = useState<Connection>('checking')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    const timeout = window.setTimeout(() => controller.abort(), 5000)
    let active = true

    async function checkBackend() {
      try {
        const response = await fetch('/api/health', {
          signal: controller.signal,
          cache: 'no-store',
        })
        if (!response.ok) throw new Error('Backend unavailable')
        const health = await response.json()
        if (active) {
          setConnection(health.service === 'ml-viz-backend' && health.status === 'ok' ? 'online' : 'offline')
        }
      } catch {
        if (active) setConnection('offline')
      } finally {
        window.clearTimeout(timeout)
      }
    }

    void checkBackend()
    return () => {
      active = false
      controller.abort()
      window.clearTimeout(timeout)
    }
  }, [attempt])

  function retry() {
    setConnection('checking')
    setAttempt(current => current + 1)
  }

  return (
    <>
      <header className="masthead">
        <span className="mark" aria-hidden="true">∿</span>
        <span>AI &amp; ML Visualization Studio</span>
      </header>
      <main>
        <PluginStudio />
        <h2 className="environment-heading">Môi trường cục bộ</h2>
        <p className="intro">Trạng thái kết nối giữa giao diện trực quan hóa và máy chủ tính toán trên máy của bạn.</p>
        <section aria-labelledby="services">
          <h2 id="services">Dịch vụ</h2>
          <dl>
            <div className="service">
              <dt>Giao diện <small>React · Vite</small></dt>
              <dd><code>{window.location.host}</code><span className="state online">Đang chạy</span></dd>
            </div>
            <div className="service">
              <dt>Máy chủ tính toán <small>Python · FastAPI</small></dt>
              <dd><code>127.0.0.1:8000</code><span className={'state ' + connection} role="status">{statusText[connection]}</span></dd>
            </div>
          </dl>
          <footer>
            <button onClick={retry} disabled={connection === 'checking'}>Kiểm tra lại</button>
            <a href="/api/health">Xem phản hồi API <span aria-hidden="true">↗</span></a>
          </footer>
        </section>
        <SampleSession />
        <TorchProbe />
      </main>
    </>
  )
}

createRoot(document.getElementById('root')!).render(<StrictMode><Studio /></StrictMode>)

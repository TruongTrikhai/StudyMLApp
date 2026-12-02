import { useEffect, useRef, useState } from 'react'
import type { ComponentType, FormEvent } from 'react'
import { LiveSession } from './core/session/liveSession'
import type { RunState } from './core/session/liveSession'
import { plugins } from './registry'
import type { AlgorithmPlugin, Metric, Preset, SceneAdapter } from './registry'

interface Assets { Lesson: ComponentType; mount: SceneAdapter; presets: Preset[] }
const states = {
  idle: 'Sẵn sàng', updating: 'Đang cập nhật', connecting: 'Đang kết nối', computing: 'Đang tính', streaming: 'Đang nhận bước',
  cancelling: 'Đang hủy', cancelled: 'Đã hủy', done: 'Hoàn thành', error: 'Có lỗi',
}

function Workbench({ plugin, assets, preset }: { plugin: AlgorithmPlugin; assets: Assets; preset: Preset }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const scene = useRef<ReturnType<SceneAdapter> | null>(null)
  const session = useRef<LiveSession | null>(null)
  const controls = [...plugin.hyperparameters, ...(preset.hyperparameters ?? [])]
  const [values, setValues] = useState<Record<string, number>>(() =>
    Object.fromEntries(controls.map(p => [p.key, p.initial])))
  const live = plugin.sliderInteractionMode === 'live-debounced'
  const [state, setState] = useState<RunState>('idle')
  const [step, setStep] = useState<number | null>(null)
  const [metrics, setMetrics] = useState<Metric[]>([])
  const [error, setError] = useState('')
  const busy = ['connecting', 'computing', 'streaming', 'updating', 'cancelling'].includes(state)

  useEffect(() => {
    try {
      scene.current = assets.mount(canvas.current!, preset)
      session.current = new LiveSession(plugin.id, preset.dataset, (next, message) => {
        setState(next)
        setError(message ?? '')
        if (next === 'computing' || next === 'connecting') setStep(null)
      }, frame => {
        setMetrics(scene.current!.apply(frame))
        setStep(frame.stepId)
      })
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Không thể mở cảnh.')
      setState('error')
    }
    return () => {
      session.current?.close()
      session.current = null
      scene.current?.dispose()
      scene.current = null
    }
  }, [assets, preset, plugin.id])

  function start(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const params = Object.fromEntries(new FormData(event.currentTarget).entries())
    const numeric = Object.fromEntries(controls.map(p => [p.key, Number(params[p.key])]))
    session.current?.start({ ...preset.params, ...numeric })
  }

  function changeSlider(key: string, value: number) {
    const next = { ...values, [key]: value }
    setValues(next)
    session.current?.update({ ...preset.params, ...next })
  }
  return (
    <>
      <div className="workbench">
        <form onSubmit={start} className="controls">
          <h3>Điều khiển</h3>
          <p className="preset-name">{preset.name}</p>
          {controls.map(p => <label key={p.key}>
            <span>{p.label}{live && <output htmlFor={'param-' + p.key}>{values[p.key]}</output>}</span>
            {live ? <input id={'param-' + p.key} name={p.key} type="range" aria-label={p.label}
              min={p.min} max={p.max} step={p.step} value={values[p.key]} disabled={state === 'cancelling'}
              onChange={e => changeSlider(p.key, Number(e.target.value))} />
              : <input name={p.key} type="number" required defaultValue={p.initial}
                min={p.min} max={p.max} step={p.step} disabled={busy} />}
          </label>)}
          <button type="submit" disabled={busy || !preset.dataset.length}>Chạy mô hình</button>
          {busy && <button type="button" onClick={() => session.current?.cancel()} className="secondary"
            disabled={state === 'cancelling'}>Hủy phiên</button>}
          <div className="work-status" role="status">{states[state]}{step !== null && ' · Bước ' + step}</div>
          {error && <p role="alert">{error}</p>}
        </form>
        <div className="scene-pane">
          <canvas ref={canvas} role="img" aria-label="Cảnh dữ liệu của thuật toán" />
          <div className="scene-legend">{preset.legend?.map(item => <span key={item.mark}>
            <i className={'legend-' + item.mark} />{item.label}</span>)}</div>
          <dl className="metrics">{metrics.map(metric => <div key={metric.label}>
            <dt>{metric.label}</dt><dd>{metric.value}</dd></div>)}</dl>
        </div>
      </div>
      <details className="lesson"><summary>Bài học</summary><assets.Lesson /></details>
    </>
  )
}

function PluginPage({ plugin }: { plugin: AlgorithmPlugin }) {
  const [assets, setAssets] = useState<Assets | null>(null)
  const [error, setError] = useState('')
  const [index, setIndex] = useState(0)
  useEffect(() => {
    let current = true
    Promise.all([plugin.theoryLoader(), plugin.sceneAdapter(), plugin.presetsLoader()])
      .then(([lesson, scene, presets]) => {
        if (!presets.default.length) throw new Error('Plugin chưa có preset.')
        if (current) setAssets({ Lesson: lesson.default, mount: scene.default, presets: presets.default })
      })
      .catch(e => { if (current) setError(String(e)) })
    return () => { current = false }
  }, [plugin])
  return <section className="plugin-page" aria-label={plugin.name}>
    <div className="plugin-title">
      <h2>{plugin.name}</h2>
      <span>{plugin.computeBackend}</span><span title={plugin.fidelityNote}>{plugin.architectureFidelity}</span>
    </div>
    {error && <p role="alert">{error}</p>}
    {!assets && !error && <p role="status">Đang tải plugin…</p>}
    {assets && <>
      {assets.presets.length > 1 && <label className="mode-select">Chế độ / bộ dữ liệu <select value={index} onChange={e => setIndex(Number(e.target.value))}>
        {assets.presets.map((item, i) => <option key={i} value={i}>{item.name}</option>)}
      </select></label>}
      <Workbench key={index} plugin={plugin} assets={assets} preset={assets.presets[index]} />
    </>}
  </section>
}

export function PluginStudio() {
  const [selected, setSelected] = useState(plugins[0]?.id ?? '')
  const plugin = plugins.find(item => item.id === selected)
  return <div className="algorithm-studio">
    <div className="studio-heading">
      <h1>Studio thuật toán</h1>
      <label>Danh mục thuật toán <select value={selected} onChange={e => setSelected(e.target.value)}>
        <option value="">Chọn thuật toán</option>
        {plugins.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select></label>
    </div>
    {plugin && <PluginPage key={plugin.id} plugin={plugin} />}
  </div>
}

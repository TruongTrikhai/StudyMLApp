import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { ComponentType, FormEvent } from 'react'
import { LiveSession } from './core/session/liveSession'
import type { RunState } from './core/session/liveSession'
import { emptyPlayback } from './core/playback/playback'
import { PlaybackControls } from './PlaybackControls'
import { LessonPanel } from './core/lesson/LessonPanel'
import type { SceneTarget } from './core/lesson/targets'
import { plugins } from './registry'
import type { AlgorithmPlugin, Frame, LessonProps, Metric, Preset, SceneAdapter, SceneProps, SceneProvider } from './registry'

type Assets = { Lesson: ComponentType<LessonProps>; presets: Preset[] } & (
  | { mount: SceneAdapter; Scene?: never; Provider?: never; Controls?: never }
  | { Scene: ComponentType<SceneProps>; Provider?: SceneProvider; Controls?: ComponentType; mount?: never }
)
const states = {
  idle: 'Ready', updating: 'Updating', connecting: 'Connecting', computing: 'Computing', streaming: 'Receiving steps',
  cancelling: 'Canceling', cancelled: 'Canceled', done: 'Complete', error: 'Error',
}

function Workbench({ plugin, assets, preset: initialPreset }: { plugin: AlgorithmPlugin; assets: Assets; preset: Preset }) {
  const [preset, setPreset] = useState(initialPreset)
  const canvas = useRef<HTMLCanvasElement>(null)
  const scene = useRef<ReturnType<SceneAdapter> | null>(null)
  const session = useRef<LiveSession | null>(null)
  const lastFrame = useRef<Frame | null>(null)
  const selectedTarget = useRef<SceneTarget | null>(null)
  const [target, setTarget] = useState<SceneTarget | null>(null)
  const [view, setView] = useState<'2D' | '3D'>('2D')
  const [sceneRun, setSceneRun] = useState(0)
  const [sceneError, setSceneError] = useState('')
  const controls = [...plugin.hyperparameters, ...(preset.hyperparameters ?? [])]
  const [values, setValues] = useState<Record<string, number>>(() =>
    Object.fromEntries(controls.map(p => [p.key, p.initial])))
  const draft = useRef(values)
  const pending = useRef(false)
  const live = plugin.sliderInteractionMode === 'live-debounced'
  const limit = preset.maxDatasetPoints ?? plugin.maxDatasetPoints
  const allowed = preset.dataset.length > 0 && (!limit || preset.dataset.length <= limit)
  const [state, setState] = useState<RunState>('idle')
  const [displayed, setDisplayed] = useState<{ frame: Frame; finalEpoch: boolean } | null>(null)
  const step = displayed?.frame.stepId ?? null
  const [history, setHistory] = useState(emptyPlayback)
  const playbackEnabled = plugin.supportsPlayback && initialPreset.playback !== false
  const [metrics, setMetrics] = useState<Metric[]>([])
  const [visibleTargets, setVisibleTargets] = useState<SceneTarget[]>()
  const [error, setError] = useState('')
  const busy = ['connecting', 'computing', 'streaming', 'updating', 'cancelling'].includes(state)
  const waitingForFrame = busy && (!live || step === null)

  function applyFrame(adapter: ReturnType<SceneAdapter>, frame: Frame) {
    setMetrics(adapter.apply(frame))
    const visible = adapter.visibleTargets
    setVisibleTargets(visible)
    if (visible && selectedTarget.current && !visible.includes(selectedTarget.current)) selectTarget(null)
  }

  useEffect(() => {
    if (!assets.mount) return
    let current = true
    setSceneError('')
    async function mount(mountCanvas: SceneAdapter) {
      try {
        const adapter = view === '3D' && plugin.scene3D ? (await plugin.scene3D()).default : mountCanvas
        if (!current || !canvas.current) return
        scene.current = adapter(canvas.current, preset)
        if (lastFrame.current) applyFrame(scene.current, lastFrame.current)
        if (selectedTarget.current) scene.current.highlight?.(selectedTarget.current)
      } catch (e) {
        if (current) setSceneError(e instanceof Error ? e.message : 'Could not open the scene.')
      }
    }
    void mount(assets.mount)
    return () => {
      current = false
      scene.current?.dispose()
      scene.current = null
    }
  }, [assets, preset, plugin, view, sceneRun])

  useLayoutEffect(() => {
    session.current = new LiveSession(plugin.id, initialPreset.dataset, (next, message) => {
      if ((next === 'connecting' || next === 'cancelled') && lastFrame.current) {
        lastFrame.current = null
        selectedTarget.current = null
        setTarget(null)
        setDisplayed(null)
        setMetrics([])
        setVisibleTargets(undefined)
        setSceneRun(run => run + 1)
      }
      setState(next)
      setError(message ?? '')
    }, (frame, params) => {
      lastFrame.current = frame
      if (scene.current) applyFrame(scene.current, frame)
      setDisplayed({ frame, finalEpoch: frame.stepId === params.epochs })
    }, playbackEnabled ? setHistory : undefined, initialPreset.seed, plugin.playbackStepMs)
    return () => {
      session.current?.close()
      session.current = null
      lastFrame.current = null
    }
  }, [initialPreset, plugin, playbackEnabled])

  function editPreset(next: Preset) {
    lastFrame.current = null
    setDisplayed(null)
    setPreset(next)
    session.current?.replaceInputs(next.dataset, next.seed ?? 0, { ...next.params, ...draft.current })
  }

  function start(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!allowed) return
    pending.current = false
    session.current?.start({ ...preset.params, ...draft.current })
  }

  function changeSlider(key: string, value: number) {
    const next = { ...draft.current, [key]: value }
    draft.current = next
    setValues(next)
    if (live && allowed) session.current?.update({ ...preset.params, ...next })
    else pending.current = true
  }

  function applySlider() {
    if (live || !allowed || !pending.current) return
    pending.current = false
    session.current?.commit({ ...preset.params, ...draft.current })
  }
  function selectTarget(next: SceneTarget | null) {
    selectedTarget.current = next
    scene.current?.highlight?.(next)
    setTarget(next)
  }
  const content = (
    <div className="workbench">
      <div className="lesson-sidebar">
        <LessonPanel Lesson={assets.Lesson} preset={preset} step={step} finalEpoch={displayed?.finalEpoch ?? false}
          target={target} visibleTargets={visibleTargets} onSelect={selectTarget} />
        <form onSubmit={start} className="controls">
          <h3>Controls</h3>
          <p className="preset-name">{preset.name}</p>
          {limit !== undefined
            ? <small className="dataset-size">{preset.dataset.length.toLocaleString('en-US')} / {limit.toLocaleString('en-US')} points</small>
            : preset.inputDescription && <small className="dataset-size">{preset.inputDescription}</small>}
          <small>{controls.length || assets.Controls
            ? live ? 'Model sliders update after a brief pause while dragging.' : 'Release a model slider to apply its value.'
            : 'Model parameters are set by this preset.'}</small>
          {assets.Controls && <assets.Controls />}
          {controls.map(p => <label key={p.key}>
            <span>{p.label}<output htmlFor={'param-' + p.key}>{values[p.key]}</output></span>
            <input id={'param-' + p.key} name={p.key} type="range" aria-label={p.label}
              min={p.min} max={p.max} step={p.step} value={values[p.key]} disabled={state === 'cancelling'}
              onChange={e => changeSlider(p.key, Number(e.target.value))}
              onPointerUp={applySlider} onKeyUp={applySlider} />
          </label>)}
          <button type="submit" disabled={busy || !allowed}>Run model</button>
          {busy && <button type="button" onClick={() => session.current?.cancel()} className="secondary"
            disabled={state === 'cancelling'}>Cancel run</button>}
          <div className="work-status" role="status">
            {playbackEnabled && state === 'streaming' && history.cursor !== null && !history.playing
              ? 'Paused' : states[state]}{step !== null && !['connecting', 'computing', 'updating'].includes(state) && ' · Step ' + step}
          </div>
          {error && <p role="alert">{error}</p>}
        </form>
      </div>
      <div className="scene-pane">
        {plugin.scene3D && <div className="view-switch" role="group" aria-label="View">
          {view === '3D' && <small>Drag to rotate · Scroll to zoom</small>}
          {(['2D', '3D'] as const).map(mode => <button key={mode} type="button"
            aria-pressed={view === mode} onClick={() => setView(mode)}>{mode}</button>)}
        </div>}
        <div className="scene-stage" aria-busy={waitingForFrame}>
          {assets.Scene ? <assets.Scene frame={displayed?.frame ?? null} preset={preset}
            playbackStepMs={plugin.playbackStepMs && plugin.playbackStepMs / history.speed} /> :
            <canvas key={view + sceneRun} ref={canvas} role="img" aria-label="Algorithm data plot" />}
          {waitingForFrame && <span className="computing-badge">{state === 'cancelling' ? 'Canceling…' : 'Computing…'}</span>}
        </div>
        {sceneError && <p role="alert">{sceneError}</p>}
        <div className="scene-legend">{preset.legend?.map(item => <span key={item.mark}>
          <i className={'legend-' + item.mark} />{item.label}</span>)}</div>
        <dl className="metrics">{metrics.map(metric => <div key={metric.label}>
          <dt>{metric.label}</dt><dd>{metric.value}</dd></div>)}</dl>
        {playbackEnabled && <PlaybackControls state={history} getPlayer={() => session.current?.playback}
          label={initialPreset.playback ? initialPreset.playback.label : undefined}
          disabled={!allowed || ['connecting', 'computing', 'updating', 'cancelling', 'error'].includes(state)}
          reset={allowed && state !== 'idle' && state !== 'cancelling'
            ? () => session.current?.start({ ...preset.params, ...draft.current }, false) : undefined} />}
      </div>
    </div>
  )
  return assets.Provider
    ? <assets.Provider frame={displayed?.frame ?? null} preset={preset} onEditPreset={editPreset}>{content}</assets.Provider>
    : content
}

function PluginPage({ plugin }: { plugin: AlgorithmPlugin }) {
  const [assets, setAssets] = useState<Assets | null>(null)
  const [error, setError] = useState('')
  const [index, setIndex] = useState(0)
  useEffect(() => {
    let current = true
    const sceneAssets = plugin.sceneComponent
      ? plugin.sceneComponent().then(({ default: Scene, Provider, Controls }) => ({ Scene, Provider, Controls }))
      : plugin.sceneAdapter().then(({ default: mount }) => ({ mount }))
    Promise.all([plugin.theoryLoader(), sceneAssets, plugin.presetsLoader()])
      .then(([lesson, scene, presets]) => {
        if (!presets.default.length) throw new Error('This plugin has no presets.')
        if (current) setAssets({ Lesson: lesson.default, ...scene, presets: presets.default })
      })
      .catch(e => { if (current) setError(String(e)) })
    return () => { current = false }
  }, [plugin])
  return <section className="plugin-page" aria-label={plugin.name}>
    <div className="plugin-title">
      <h2>{plugin.name}</h2>
      <dl>
        <div><dt>Compute backend</dt><dd>{plugin.computeBackend}</dd></div>
        <div><dt>Architecture fidelity</dt><dd title={plugin.fidelityNote}>{plugin.architectureFidelity}</dd></div>
      </dl>
    </div>
    {error && <p role="alert">{error}</p>}
    {!assets && !error && <p role="status">Loading plugin…</p>}
    {assets && <>
      {assets.presets.length > 1 && <label className="mode-select">Mode / dataset <select value={index} onChange={e => setIndex(Number(e.target.value))}>
        {assets.presets.map((item, i) => <option key={i} value={i}>{item.name}</option>)}
      </select></label>}
      <Workbench key={index} plugin={plugin} assets={assets} preset={assets.presets[index]} />
    </>}
  </section>
}

export function PluginStudio() {
  const [selected, setSelected] = useState(() => plugins.find(item => item.id === 'linear-regression')?.id ?? plugins[0]?.id ?? '')
  const plugin = plugins.find(item => item.id === selected)
  return <div className="algorithm-studio">
    <div className="studio-heading">
      <h1>Algorithm Studio</h1>
      <label>Algorithm catalog <select value={selected} onChange={e => setSelected(e.target.value)}>
        <option value="">Choose an algorithm</option>
        {plugins.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select></label>
    </div>
    {plugin && <PluginPage key={plugin.id} plugin={plugin} />}
  </div>
}

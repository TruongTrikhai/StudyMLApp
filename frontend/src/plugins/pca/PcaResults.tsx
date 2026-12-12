import { useEffect, useId, useMemo, useState } from 'react'
import type { SceneProps } from '../../registry'
import ProjectionPlot, { useProjectionPlot } from './ProjectionPlot'
import { coordinate, number, percent, triple, usePca } from './PcaContext'
import type { PcaSpace } from './space'
import './results.css'

export { Provider } from './PcaContext'

function ProjectionFigure({ plot, space, scores }: {
  plot: ReturnType<typeof useProjectionPlot>; space: PcaSpace; scores: ArrayLike<number>
}) {
  const { dataset, index, selectPoint, phase } = usePca()
  const [progress, setProgress] = useState(0)
  const [playFrom, setPlayFrom] = useState<number | null>(null)
  const sliderId = useId()
  const options = useMemo(() => dataset.map((_, i) => <option key={i} value={i}>Point {i + 1}</option>), [dataset])
  const t = progress / 100
  useEffect(() => {
    if (playFrom === null) return
    const started = performance.now()
    const tick = (now: number) => {
      const next = Math.min(100, playFrom + Math.floor(Math.max(0, now - started) / 30))
      setProgress(next)
      if (next === 100) setPlayFrom(null)
      else frame = requestAnimationFrame(tick)
    }
    let frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [playFrom])

  function togglePlayback() {
    if (playFrom !== null) { setPlayFrom(null); return }
    const from = progress === 100 ? 0 : progress
    setProgress(from)
    setPlayFrom(from)
  }
  return <figure className="pca-figure" aria-label="PCA projection">
    <figcaption>PC1–PC2 projection plane</figcaption>
    <ProjectionPlot plot={plot} space={space} index={index} progress={t} phase={phase} onPick={selectPoint} />
    <p className="pca-focus-note">{phase === 'center' ? 'Centering · The green arrow runs from μ to the original location of point ' + (index + 1) + '.'
      : phase === 'project' ? 'Projection · The purple arrow runs from μ to the projection of point ' + (index + 1) + ' onto PC1–PC2.'
      : 'Variance · Each purple segment joins an original point to its projection. Its length is the magnitude of the PC3 coordinate discarded by the projection.'}</p>
    <p className="pca-hint">The three axes meet at the sample mean μ. Click a point to see its projection, drag to rotate, and scroll to zoom.</p>
    <div className="pca-progress">
      <div className="pca-slider">
        <label htmlFor={sliderId}>Projection progress</label><output htmlFor={sliderId} aria-live="off">{progress}%</output>
        <input id={sliderId} type="range" min="0" max="100" step="1" value={progress}
          aria-valuetext={progress + '%'} onPointerDown={() => setPlayFrom(null)}
          onChange={e => { setPlayFrom(null); setProgress(e.currentTarget.valueAsNumber) }} />
        <small>Original point</small><small>PC1–PC2 plane</small>
      </div>
      <button type="button" onClick={togglePlayback}>
        {playFrom !== null ? 'Pause' : progress === 100 ? 'Replay projection' : 'Play projection'}
      </button>
    </div>
    <label className="pca-picker">Selected point
      <select value={index} onChange={e => selectPoint(Number(e.target.value))}>
        {options}
      </select>
    </label>
    <dl className="pca-inspector" aria-live={playFrom === null ? 'polite' : 'off'}>
      <div><dt><i className="pca-source" />Original point</dt><dd>{triple(dataset[index])}</dd></div>
      <div><dt><i className="pca-dot" />Current position</dt><dd>{triple(space.coordinatesAt(index, t))}</dd></div>
      <div><dt><i className="pca-ring" />3D projection</dt><dd>{triple(space.coordinatesAt(index, 1))}</dd></div>
      <div><dt>Remaining distance</dt><dd>{coordinate((1 - t) * Math.abs(scores[3 * index + 2]))}</dd></div>
    </dl>
  </figure>
}

export default function PcaResults({ frame, preset }: SceneProps) {
  const { result } = usePca()
  const plot = useProjectionPlot()
  if (!frame) return <p className="pca-results">Run the model to see the principal axes and projected coordinates.</p>
  if (!result) {
    return <p role="alert">The PCA result is incomplete or has the wrong shape.</p>
  }
  const { mean, axes, variance, ratios, scores, space } = result

  return <section className="pca-results" aria-label="PCA results">
    <p>Sample mean <strong>{triple(mean)}</strong></p>
    <ProjectionFigure key={frame.sessionId} plot={plot} space={space} scores={scores} />
    <div className="pca-table">
      <table>
        <caption>Principal axes</caption>
        <thead><tr><th>Axis</th><th>Direction (x, y, z)</th><th>Variance</th><th>Explained variance ratio</th></tr></thead>
        <tbody>{Array.from(variance, (value, i) =>
          <tr key={i}><th scope="row">PC{i + 1}</th><td>{triple(axes.subarray(3 * i, 3 * i + 3))}</td>
            <td>{number.format(value)}</td><td>{percent.format(ratios[i])}</td></tr>)}</tbody>
      </table>
    </div>
    <div className="pca-table">
      <table>
        <caption>Projected coordinates by point</caption>
        <thead><tr><th>Original point (x, y, z)</th><th>PC1</th><th>PC2</th><th>PC3</th></tr></thead>
        <tbody>{preset.dataset.map((point, i) =>
          <tr key={i}><th scope="row">{triple(point)}</th>
            {Array.from(scores.subarray(3 * i, 3 * i + 3), (value, j) => <td key={j}>{coordinate(value)}</td>)}</tr>)}</tbody>
      </table>
    </div>
  </section>
}

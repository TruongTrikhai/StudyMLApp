import { useEffect, useId, useMemo, useState } from 'react'
import type { SceneProps } from '../../registry'
import ProjectionPlot from './ProjectionPlot'
import { coordinate, number, percent, triple, usePca } from './PcaContext'
import type { PcaSpace } from './space'
import './results.css'

export { Provider } from './PcaContext'

function ProjectionFigure({ space, scores }: { space: PcaSpace; scores: ArrayLike<number> }) {
  const { dataset, index, selectPoint, phase } = usePca()
  const [progress, setProgress] = useState(0)
  const [playFrom, setPlayFrom] = useState<number | null>(null)
  const sliderId = useId()
  const options = useMemo(() => dataset.map((_, i) => <option key={i} value={i}>Điểm {i + 1}</option>), [dataset])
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
  return <figure className="pca-figure" aria-label="Phép chiếu PCA">
    <figcaption>Mặt phẳng chiếu PC1–PC2</figcaption>
    <ProjectionPlot space={space} index={index} progress={t} phase={phase} onPick={selectPoint} />
    <p className="pca-focus-note">{phase === 'center' ? 'Định tâm · Mũi tên xanh đi từ μ đến vị trí gốc của điểm ' + (index + 1) + '.'
      : phase === 'project' ? 'Phép chiếu · Mũi tên tím đi từ μ đến hình chiếu của điểm ' + (index + 1) + ' trên PC1–PC2.'
      : 'Phương sai · Mỗi đoạn tím nối một điểm gốc với hình chiếu của nó. Độ dài là độ lớn của tọa độ PC3 bị bỏ khi chiếu.'}</p>
    <p className="pca-hint">Ba trục gặp nhau tại trung bình mẫu μ. Bấm một điểm để xem hình chiếu, kéo để xoay và cuộn để thu phóng.</p>
    <div className="pca-progress">
      <div className="pca-slider">
        <label htmlFor={sliderId}>Tiến độ chiếu</label><output htmlFor={sliderId} aria-live="off">{progress}%</output>
        <input id={sliderId} type="range" min="0" max="100" step="1" value={progress}
          aria-valuetext={progress + '%'} onPointerDown={() => setPlayFrom(null)}
          onChange={e => { setPlayFrom(null); setProgress(e.currentTarget.valueAsNumber) }} />
        <small>Điểm gốc</small><small>Mặt phẳng PC1–PC2</small>
      </div>
      <button type="button" onClick={togglePlayback}>
        {playFrom !== null ? 'Tạm dừng' : progress === 100 ? 'Chiếu lại' : 'Phát phép chiếu'}
      </button>
    </div>
    <label className="pca-picker">Điểm đang xét
      <select value={index} onChange={e => selectPoint(Number(e.target.value))}>
        {options}
      </select>
    </label>
    <dl className="pca-inspector" aria-live={playFrom === null ? 'polite' : 'off'}>
      <div><dt><i className="pca-source" />Điểm gốc</dt><dd>{triple(dataset[index])}</dd></div>
      <div><dt><i className="pca-dot" />Vị trí hiện tại</dt><dd>{triple(space.coordinatesAt(index, t))}</dd></div>
      <div><dt><i className="pca-ring" />Hình chiếu trong 3D</dt><dd>{triple(space.coordinatesAt(index, 1))}</dd></div>
      <div><dt>Khoảng cách còn lại</dt><dd>{coordinate((1 - t) * Math.abs(scores[3 * index + 2]))}</dd></div>
    </dl>
  </figure>
}

export default function PcaResults({ frame, preset }: SceneProps) {
  const { result } = usePca()
  if (!frame) return <p className="pca-results">Chạy mô hình để xem các trục chính và tọa độ chiếu.</p>
  if (!result) {
    return <p role="alert">Kết quả PCA thiếu dữ liệu hoặc sai kích thước.</p>
  }
  const { mean, axes, variance, ratios, scores, space } = result

  return <section className="pca-results" aria-label="Kết quả PCA">
    <p>Trung bình mẫu <strong>{triple(mean)}</strong></p>
    <ProjectionFigure key={frame.sessionId} space={space} scores={scores} />
    <div className="pca-table">
      <table>
        <caption>Các trục chính</caption>
        <thead><tr><th>Trục</th><th>Hướng (x; y; z)</th><th>Phương sai</th><th>Tỷ lệ giải thích</th></tr></thead>
        <tbody>{Array.from(variance, (value, i) =>
          <tr key={i}><th scope="row">PC{i + 1}</th><td>{triple(axes.subarray(3 * i, 3 * i + 3))}</td>
            <td>{number.format(value)}</td><td>{percent.format(ratios[i])}</td></tr>)}</tbody>
      </table>
    </div>
    <div className="pca-table">
      <table>
        <caption>Tọa độ chiếu theo từng điểm</caption>
        <thead><tr><th>Điểm gốc (x; y; z)</th><th>PC1</th><th>PC2</th><th>PC3</th></tr></thead>
        <tbody>{preset.dataset.map((point, i) =>
          <tr key={i}><th scope="row">{triple(point)}</th>
            {Array.from(scores.subarray(3 * i, 3 * i + 3), (value, j) => <td key={j}>{coordinate(value)}</td>)}</tr>)}</tbody>
      </table>
    </div>
  </section>
}

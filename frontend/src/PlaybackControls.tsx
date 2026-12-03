import type { Playback, PlaybackState } from './core/playback/playback'

const lockedHint = 'Bước cũ đã rời bộ đệm RAM. Chọn “Chạy lại từ bước 0” để xem lại.'

export function PlaybackControls({ state, getPlayer, reset, disabled }: {
  state: PlaybackState; getPlayer: () => Playback | undefined; reset?: () => void; disabled: boolean
}) {
  const { first, latest, cursor, target, available, playing, ended, speed } = state
  const position = target ?? 0
  const min = first ?? 0, max = latest ?? 0
  const contains = (step: number) => available.some(([a, b]) => a <= step && step <= b)
  const ready = cursor !== null && !disabled
  const locked = available.reduce((count, [a, b]) => count + b - a + 1, 0) < max - min + 1 && first !== null
  const percent = (step: number) => 100 * Math.max(0, Math.min(1, (step - min) / (max - min || 1)))
  return <div className="playback" role="group" aria-label="Phát lại lịch sử">
    <div className="playback-caption">
      <label htmlFor="timeline">Lịch sử bước học</label>
      <output htmlFor="timeline">{cursor === null ? 'Chưa có bước' : 'Bước ' + cursor + ' / ' + latest}</output>
    </div>
    <div className="timeline" title={locked ? lockedHint : undefined}>
      <div className="timeline-track" aria-hidden="true">{available.map(([a, b]) => {
        const left = percent(a - 0.5)
        return <i key={a} style={{ left: left + '%', width: (max === min ? 100 : percent(b + 0.5) - left) + '%' }} />
      })}</div>
      <input id="timeline" type="range" min={min} max={max} step="1" value={position}
        aria-valuetext={'Bước ' + position} aria-describedby={locked ? 'timeline-lock' : undefined}
        disabled={!ready || max === min} onChange={e => getPlayer()?.seek(Number(e.target.value))} />
    </div>
    <div className="playback-buttons">
      <button type="button" disabled={!ready || (ended && available.length === 1 && available[0][0] === max)}
        onClick={() => playing ? getPlayer()?.pause() : getPlayer()?.play()}>{playing && ready ? 'Tạm dừng' : 'Phát'}</button>
      <button type="button" className="secondary" disabled={!ready || !contains(position - 1)}
        onClick={() => getPlayer()?.step(-1)}>Lùi 1 bước</button>
      <button type="button" className="secondary" disabled={!ready || !(contains(position + 1) || (position === latest && !ended))}
        onClick={() => getPlayer()?.step(1)}>Tiến 1 bước</button>
      <label>Tốc độ <select value={speed} onChange={e => getPlayer()?.setSpeed(Number(e.target.value))}>
        {[0.25, 0.5, 1, 2, 4].map(rate => <option key={rate} value={rate}>{rate.toLocaleString('vi-VN')}×</option>)}
      </select></label>
      <button type="button" className="secondary" disabled={!reset} onClick={reset}>Chạy lại từ bước 0</button>
    </div>
    {locked && <small id="timeline-lock">Vùng xám đã khóa. {lockedHint}</small>}
  </div>
}

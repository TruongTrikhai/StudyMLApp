import { lockedRanges } from './core/playback/playback'
import type { Interval, Playback, PlaybackState } from './core/playback/playback'

function cacheHint(locked: Interval[]) {
  if (!locked.length) return
  const single = locked.length === 1 && locked[0][0] === locked[0][1]
  const ranges = locked.map(([a, b]) => a === b ? String(a) : a + '–' + b).join(', ')
  const message = single ? 'Step ' + ranges + ' is locked.' : 'Steps ' + ranges + ' are locked.'
  return message + ' The striped area is outside the cache. Select “Restart from step 0” to replay from the beginning.'
}

export function PlaybackControls({ state, getPlayer, reset, disabled, label = 'Training history' }: {
  state: PlaybackState; getPlayer: () => Playback | undefined; reset?: () => void; disabled: boolean; label?: string
}) {
  const { first, latest, cursor, target, available, playing, ended, speed } = state
  const position = target ?? 0
  const min = first ?? 0, max = latest ?? 0
  const contains = (step: number) => available.some(([a, b]) => a <= step && step <= b)
  const ready = cursor !== null && !disabled
  const hint = cacheHint(lockedRanges(state))
  const percent = (step: number) => 100 * Math.max(0, Math.min(1, (step - min) / (max - min || 1)))
  return <div className="playback" role="group" aria-label="Playback">
    <div className="playback-caption">
      <label htmlFor="timeline">{label}</label>
      <output htmlFor="timeline">{cursor === null ? 'No steps yet' : 'Step ' + cursor + ' / ' + latest}</output>
    </div>
    <div className="timeline" title={hint}>
      <div className="timeline-track" aria-hidden="true">{available.map(([a, b]) => {
        const left = percent(a - 0.5)
        return <i key={a} style={{ left: left + '%', width: (max === min ? 100 : percent(b + 0.5) - left) + '%' }} />
      })}</div>
      <input id="timeline" type="range" min={min} max={max} step="1" value={position}
        aria-valuetext={'Step ' + position} aria-describedby={hint ? 'timeline-lock' : undefined}
        disabled={!ready || max === min} onChange={e => getPlayer()?.seek(Number(e.target.value))} />
    </div>
    <div className="playback-buttons">
      <button type="button" disabled={!ready || (ended && available.length === 1 && available[0][0] === max)}
        onClick={() => playing ? getPlayer()?.pause() : getPlayer()?.play()}>{playing && ready ? 'Pause' : 'Play'}</button>
      <button type="button" className="secondary" disabled={!ready || !contains(position - 1)}
        onClick={() => getPlayer()?.step(-1)}>Step back</button>
      <button type="button" className="secondary" disabled={!ready || !(contains(position + 1) || (position === latest && !ended))}
        onClick={() => getPlayer()?.step(1)}>Step forward</button>
      <label>Speed <select value={speed} onChange={e => getPlayer()?.setSpeed(Number(e.target.value))}>
        {[0.25, 0.5, 1, 2, 4].map(rate => <option key={rate} value={rate}>{rate.toLocaleString('en-US')}×</option>)}
      </select></label>
      <button type="button" className="secondary" disabled={!reset} onClick={reset}>Restart from step 0</button>
    </div>
    {hint && <small id="timeline-lock">{hint}</small>}
  </div>
}

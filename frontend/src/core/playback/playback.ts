import type { Frame } from '../../registry'

export type Interval = [number, number]
export interface PlaybackState {
  first: number | null
  latest: number | null
  cursor: number | null
  target: number | null
  available: Interval[]
  playing: boolean
  ended: boolean
  speed: number
}
export const emptyPlayback: PlaybackState = {
  first: null, latest: null, cursor: null, target: null, available: [], playing: false, ended: false, speed: 1,
}

// Local steps can remain playable on either side of an expired server snapshot.
export function lockedRanges({ first, latest, available }: PlaybackState): Interval[] {
  if (first === null || latest === null) return []
  const gaps: Interval[] = []
  let next = first
  for (const [start, end] of available) {
    if (next < start) gaps.push([next, start - 1])
    next = end + 1
  }
  if (next <= latest) gaps.push([next, latest])
  return gaps
}

// Retain at most 500 small packets. Heavy entries contain only a step ID.
export class Playback {
  private small = new Map<number, Frame>()
  private heavy = new Set<number>()
  private newest: Frame | null = null
  private credit: number | null = null
  private fetching: number | null = null
  private advanceOnArrival = false
  private timer?: ReturnType<typeof setTimeout>
  private state = { ...emptyPlayback }
  private show: (frame: Frame) => void
  private publish: (state: PlaybackState) => void
  private ack: (step: number) => void
  private fetchStep: (step: number) => void
  private stepMs: number
  constructor(
    show: (frame: Frame) => void, publish: (state: PlaybackState) => void,
    ack: (step: number) => void, fetchStep: (step: number) => void, stepMs = 120,
  ) {
    this.show = show
    this.publish = publish
    this.ack = ack
    this.fetchStep = fetchStep
    this.stepMs = stepMs
  }

  reset(playing = false) {
    clearTimeout(this.timer)
    this.small.clear()
    this.heavy.clear()
    this.newest = null
    this.credit = this.fetching = null
    this.advanceOnArrival = false
    this.state = { ...emptyPlayback, playing, speed: this.state.speed }
    this.emit()
  }

  private emit() { this.publish({ ...this.state }) }

  private ranges() {
    const spans: Interval[] = []
    const ids = [...this.small.keys(), ...this.heavy].sort((a, b) => a - b)
    for (const id of ids) {
      const last = spans.at(-1)
      if (last && last[1] + 1 === id) last[1] = id
      else spans.push([id, id])
    }
    this.state.available = spans
  }

  window(bounds: Interval | null) {
    let removed = false
    for (const id of this.heavy) {
      if (!bounds || id < bounds[0] || id > bounds[1]) {
        this.heavy.delete(id)
        removed = true
      }
    }
    if (removed) {
      this.ranges()
      const target = this.state.target
      if (target !== null && target !== this.state.cursor && !this.small.has(target) && !this.heavy.has(target)) {
        this.state.target = this.state.cursor
        this.pause()
      } else this.emit()
    }
  }

  append(frame: Frame, heavy: boolean) {
    const id = frame.stepId
    const follow = this.state.first === null || this.advanceOnArrival ||
      (this.state.playing && this.state.target === this.state.latest)
    this.advanceOnArrival = false
    this.state.first ??= id
    this.state.latest = id
    this.credit = id
    this.newest = frame
    if (heavy) this.heavy.add(id)
    else {
      this.small.set(id, frame)
      if (this.small.size > 500) this.small.delete(this.small.keys().next().value!)
    }
    this.ranges()
    if (follow) this.select(id)
    else this.emit()
  }

  private select(id: number) {
    this.state.target = id
    const frame = this.newest?.stepId === id ? this.newest : this.small.get(id)
    if (frame) {
      this.show(frame)
      this.state.cursor = id
      this.schedule()
    } else if (this.heavy.has(id) && this.fetching === null) {
      this.fetching = id
      this.fetchStep(id)
    }
    this.emit()
  }

  snapshot(id: number, frame: Frame | null) {
    if (this.fetching !== id) return
    this.fetching = null
    if (!frame) {
      this.heavy.delete(id)
      this.ranges()
    }
    const target = this.state.target
    if (target === id && frame) {
      this.show(frame)
      this.state.cursor = id
      this.schedule()
    } else if (target !== null && this.heavy.has(target) && target !== this.state.cursor) {
      this.select(target)
      return
    } else if (target === id) {
      this.state.target = this.state.cursor
      this.pause()
    }
    this.emit()
  }

  seek(id: number) {
    this.pause()
    if (this.small.has(id) || this.heavy.has(id)) this.select(id)
  }

  private release() {
    if (this.credit !== null) {
      const id = this.credit
      this.credit = null
      this.ack(id)
    }
  }

  step(delta: -1 | 1) {
    this.pause()
    const target = this.state.target
    if (target === null) return
    const id = target + delta
    if (this.small.has(id) || this.heavy.has(id)) this.select(id)
    else if (delta === 1 && target === this.state.latest && !this.state.ended) {
      this.advanceOnArrival = true
      this.release()
    }
  }

  play() {
    if (this.state.target === null) return
    this.state.playing = true
    if (this.state.ended && this.state.target === this.state.latest) {
      const first = this.state.available[0]?.[0]
      if (first !== undefined) this.select(first)
    }
    this.schedule()
    this.emit()
  }

  pause() {
    clearTimeout(this.timer)
    this.state.playing = this.advanceOnArrival = false
    this.emit()
  }

  setSpeed(speed: number) {
    if (![0.25, 0.5, 1, 2, 4].includes(speed)) return
    this.state.speed = speed
    this.schedule()
    this.emit()
  }

  private schedule() {
    clearTimeout(this.timer)
    if (!this.state.playing || this.state.target !== this.state.cursor) return
    this.timer = setTimeout(() => {
      const cursor = this.state.cursor
      if (cursor === null) return
      const next = this.state.available.find(([, end]) => end > cursor)
      if (next) this.select(Math.max(cursor + 1, next[0]))
      else if (this.state.ended) this.pause()
      else this.release()
    }, this.stepMs / this.state.speed)
  }

  finish() {
    this.credit = null
    this.state.ended = true
    this.advanceOnArrival = false
    if (this.state.target === this.state.latest) this.pause()
    else this.emit()
  }
}

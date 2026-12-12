import { decodeSessionFrame } from '../protocol/protocol'
import { nextSessionId } from './identity'
import type { Frame } from '../../registry'
import { Playback } from '../playback/playback'
import type { PlaybackState } from '../playback/playback'

export type RunState = 'idle' | 'connecting' | 'restarting' | 'computing' | 'streaming' | 'updating' |
  'cancelling' | 'cancelled' | 'done' | 'error'
export type Params = Record<string, number | string>

export class LiveSession {
  private socket: WebSocket | null = null
  private timer: ReturnType<typeof setTimeout> | undefined
  private params: Params = {}
  private id = 0
  private revision = 0
  private accepted = -1
  private lastStep = -1
  private cancelling = false
  private lightBytes = 0
  readonly playback?: Playback

  constructor(
    private pluginId: string,
    private dataset: number[][],
    private onState: (state: RunState, message?: string) => void,
    private onFrame: (frame: Frame, params: Params) => void,
    onPlayback?: (state: PlaybackState) => void,
    private seed = 0,
    playbackStepMs?: number,
  ) {
    if (onPlayback) this.playback = new Playback(frame => onFrame(frame, this.params), onPlayback,
      step => this.control('ACK', { last_step_id: step }),
      step => this.control('GET_SNAPSHOT', { step_id: step }), playbackStepMs)
  }

  private control(type: string, fields: Record<string, number>) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify({
      type, session_id: this.id, revision: this.revision, ...fields,
    }))
  }

  close() {
    clearTimeout(this.timer)
    this.timer = undefined
    const socket = this.socket
    this.socket = null
    this.playback?.reset()
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'CANCEL', session_id: this.id }))
    socket?.close()
  }

  start(params: Params, autoplay = true) {
    this.close()
    this.params = params
    this.id = nextSessionId()
    this.revision = 0
    this.accepted = this.lastStep = -1
    this.cancelling = false
    this.playback?.reset(autoplay)
    const socket = new WebSocket('ws://127.0.0.1:8000/ws', 'mlviz.v2')
    this.socket = socket
    socket.binaryType = 'arraybuffer'
    this.onState(autoplay ? 'connecting' : 'restarting')
    socket.onopen = () => {
      if (this.socket !== socket) return
      clearTimeout(this.timer)
      this.timer = undefined
      socket.send(JSON.stringify({
        type: 'START', algo_id: this.pluginId, session_id: this.id,
        dataset: this.dataset, params: this.params, seed: this.seed,
      }))
    }
    socket.onmessage = event => {
      if (socket !== this.socket || this.timer !== undefined) return
      try {
        if (event.data instanceof ArrayBuffer) {
          if (this.accepted !== this.revision || this.cancelling) return
          const frame = decodeSessionFrame(event.data, this.id)
          if (!frame) return
          if (frame.stepId <= this.lastStep) {
            this.playback?.snapshot(frame.stepId, frame)
            return
          }
          // A streaming status can arrive well before the first usable frame.
          if (this.lastStep < 0) this.onState('streaming')
          this.lastStep = frame.stepId
          if (this.playback) this.playback.append(frame, event.data.byteLength > this.lightBytes)
          else this.onFrame(frame, this.params)
          // A parameter preview and a single-result plugin both complete immediately.
          if (!this.playback || this.revision > 0) this.control('ACK', { last_step_id: frame.stepId })
          return
        }
        const status = JSON.parse(event.data)
        if (status.session_id !== this.id || status.revision !== this.revision) return
        if (status.type === 'SNAPSHOT_MISS') {
          this.playback?.window(status.cache_window)
          this.playback?.snapshot(status.step_id, null)
          return
        }
        if (status.type !== 'STATUS') return
        if (this.cancelling && status.state !== 'cancelled' && status.state !== 'error') return
        switch (status.state) {
          case 'computing':
            // Ordered WebSocket delivery makes this the boundary between sets of binary frames.
            this.accepted = this.revision
            this.lastStep = -1
            this.lightBytes = status.light_frame_bytes
            if (autoplay || this.revision > 0) this.onState('computing')
            break
          case 'streaming':
            this.playback?.window(status.cache_window)
            break
          case 'done':
            if (this.lastStep < 0) throw new Error('The session ended before any data arrived.')
            this.playback?.finish()
            this.onState('done')
            break
          case 'cancelled': this.close(); this.onState('cancelled'); break
          case 'error': throw new Error(status.message || 'The runner encountered an error.')
        }
      } catch (e) {
        this.close()
        this.onState('error', e instanceof Error ? e.message : 'Invalid data packet.')
      }
    }
    socket.onclose = () => {
      if (socket !== this.socket) return
      this.close()
      this.onState('error', 'The connection closed. You can run the session again.')
    }
  }

  update(params: Params) {
    this.params = params
    clearTimeout(this.timer)
    if (this.lastStep >= 0) this.playback?.pause()
    this.onState('updating')
    this.timer = setTimeout(() => {
      this.commit(this.params)
    }, 80)
  }

  replaceInputs(dataset: number[][], seed: number, params: Params) {
    this.close()
    this.dataset = dataset
    this.seed = seed
    this.update(params)
  }

  commit(params: Params) {
    clearTimeout(this.timer)
    this.timer = undefined
    this.params = params
    if (this.socket?.readyState === WebSocket.CONNECTING) return
    if (this.socket?.readyState !== WebSocket.OPEN) {
      this.start(params)
      return
    }
    this.revision++
    this.playback?.reset()
    this.onState('updating')
    this.socket.send(JSON.stringify({ type: 'UPDATE_PARAMS', session_id: this.id, params }))
  }

  cancel() {
    clearTimeout(this.timer)
    this.timer = undefined
    this.playback?.pause()
    if (this.socket?.readyState !== WebSocket.OPEN) {
      this.close()
      this.onState('cancelled')
      return
    }
    this.cancelling = true
    this.onState('cancelling')
    this.socket.send(JSON.stringify({ type: 'CANCEL', session_id: this.id }))
  }
}

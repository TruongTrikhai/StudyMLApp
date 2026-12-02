import { decodeFrame } from '../protocol/protocol'
import type { Frame } from '../../registry'

export type RunState = 'idle' | 'connecting' | 'computing' | 'streaming' | 'updating' |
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

  constructor(
    private pluginId: string,
    private dataset: number[][],
    private onState: (state: RunState, message?: string) => void,
    private onFrame: (frame: Frame) => void,
  ) {}

  close() {
    clearTimeout(this.timer)
    this.timer = undefined
    const socket = this.socket
    this.socket = null
    socket?.close()
  }

  start(params: Params) {
    this.close()
    this.params = params
    this.id++
    this.revision = 0
    this.accepted = this.lastStep = -1
    this.cancelling = false
    const socket = new WebSocket('ws://127.0.0.1:8000/ws', 'mlviz.v2')
    this.socket = socket
    socket.binaryType = 'arraybuffer'
    this.onState('connecting')
    socket.onopen = () => {
      if (this.socket !== socket) return
      clearTimeout(this.timer)
      this.timer = undefined
      socket.send(JSON.stringify({
        type: 'START', algo_id: this.pluginId, session_id: this.id,
        dataset: this.dataset, params: this.params, seed: 0,
      }))
    }
    socket.onmessage = event => {
      if (socket !== this.socket || this.timer !== undefined) return
      try {
        if (event.data instanceof ArrayBuffer) {
          if (this.accepted !== this.revision || this.cancelling) return
          const frame = decodeFrame(event.data)
          if (frame.sessionId === this.id && frame.stepId > this.lastStep) {
            this.onFrame(frame)
            this.lastStep = frame.stepId
          }
          return
        }
        const status = JSON.parse(event.data)
        if (status.type !== 'STATUS' || status.session_id !== this.id || status.revision !== this.revision) return
        if (this.cancelling && status.state !== 'cancelled' && status.state !== 'error') return
        switch (status.state) {
          case 'computing':
            // Ordered WebSocket delivery makes this the boundary between sets of binary frames.
            this.accepted = this.revision
            this.lastStep = -1
            this.onState('computing')
            break
          case 'streaming': this.onState('streaming'); break
          case 'done':
            if (this.lastStep < 0) throw new Error('Phiên kết thúc trước khi nhận được dữ liệu.')
            this.onState('done')
            break
          case 'cancelled': this.close(); this.onState('cancelled'); break
          case 'error': throw new Error(status.message || 'Runner gặp lỗi.')
        }
      } catch (e) {
        this.close()
        this.onState('error', e instanceof Error ? e.message : 'Gói dữ liệu không hợp lệ.')
      }
    }
    socket.onclose = () => {
      if (socket !== this.socket) return
      this.close()
      this.onState('error', 'Kết nối đã đóng. Bạn có thể chạy lại phiên.')
    }
  }

  update(params: Params) {
    this.params = params
    clearTimeout(this.timer)
    this.onState('updating')
    this.timer = setTimeout(() => {
      this.timer = undefined
      if (this.socket?.readyState === WebSocket.CONNECTING) return
      if (this.socket?.readyState !== WebSocket.OPEN) {
        this.start(this.params)
        return
      }
      this.revision++
      this.socket.send(JSON.stringify({ type: 'UPDATE_PARAMS', session_id: this.id, params: this.params }))
    }, 80)
  }

  cancel() {
    clearTimeout(this.timer)
    this.timer = undefined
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

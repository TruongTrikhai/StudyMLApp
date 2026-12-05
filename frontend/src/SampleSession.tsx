import { useEffect, useRef, useState } from 'react'
import { decodeSessionFrame } from './core/protocol/protocol'
import { nextSessionId } from './core/session/identity'

const labels = {
  starting: 'Opening session',
  computing: 'Computing',
  cancelling: 'Canceling',
  cancelled: 'Canceled',
  done: 'Complete',
  error: 'Error',
}

type Run = {
  id: number
  state: keyof typeof labels
  message?: string
  elapsed?: number
  step?: number
}

function inProgress(run: Run | null) {
  return run?.state === 'starting' || run?.state === 'computing' || run?.state === 'cancelling'
}

export function SampleSession() {
  const socketRef = useRef<WebSocket | null>(null)
  const lastId = useRef(0)
  const sample = useRef<{ step: number; mean: number } | null>(null)
  const [run, setRun] = useState<Run | null>(null)

  useEffect(() => () => {
    const socket = socketRef.current
    socketRef.current = null
    socket?.close()
  }, [])

  function start() {
    if (inProgress(run)) return
    const id = nextSessionId()
    lastId.current = id
    sample.current = null
    const command = JSON.stringify({
      type: 'START', session_id: id, algo_id: 'sample-mean',
      dataset: [2, 4, 6, 8, 10], params: {}, seed: 0,
    })
    setRun({ id, state: 'starting' })
    if (socketRef.current?.readyState === WebSocket.OPEN) {
      socketRef.current.send(command)
      return
    }

    const socket = new WebSocket('ws://127.0.0.1:8000/ws', 'mlviz.v2')
    socket.binaryType = 'arraybuffer'
    socketRef.current = socket
    socket.onopen = () => {
      if (socketRef.current === socket) socket.send(command)
    }
    socket.onmessage = event => {
      if (socketRef.current !== socket) return
      if (event.data instanceof ArrayBuffer) {
        try {
          const frame = decodeSessionFrame(event.data, lastId.current)
          if (!frame) return
          const result = frame.tensors.find(tensor => tensor.tensorId === 2)
          if (result?.dtype !== 'f32' || result.values.length !== 1) throw new Error('Invalid sample mean')
          sample.current = { step: frame.stepId, mean: result.values[0] }
        } catch {
          socket.close(4000, 'Invalid tensor frame')
        }
        return
      }
      let status
      try {
        status = JSON.parse(event.data)
      } catch {
        socket.close(4000, 'Invalid status')
        return
      }
      if (status?.type !== 'STATUS' || status.session_id !== lastId.current) return
      const state = status.state
      if (state !== 'computing' && state !== 'cancelled' && state !== 'done' && state !== 'error') return
      if (state === 'done' && socket.protocol === 'mlviz.v2' && !sample.current) {
        setRun({ id: status.session_id, state: 'error', message: 'Missing result tensor packet.' })
        return
      }
      const result = state === 'done' ? sample.current : null
      setRun({
        id: status.session_id, state, elapsed: status.compute_ms, step: result?.step,
        message: result ? `Mean = ${result.mean}` : status.message,
      })
    }
    socket.onclose = () => {
      if (socketRef.current !== socket) return
      socketRef.current = null
      setRun(previous => previous && inProgress(previous)
        ? { id: previous.id, state: 'error', message: 'WebSocket disconnected. You can run the session again.' }
        : previous)
    }
  }

  function cancel() {
    const socket = socketRef.current
    if (run?.state !== 'computing' || socket?.readyState !== WebSocket.OPEN) return
    socket.send(JSON.stringify({ type: 'CANCEL', session_id: run.id }))
    setRun({ id: run.id, state: 'cancelling' })
  }

  return (
    <section className="sample-session" aria-labelledby="sample-title">
      <h2 id="sample-title">Sample session</h2>
      <div className="sample-body">
        <p>The Python worker calculates the mean of 2, 4, 6, 8, and 10. You can cancel while it runs.</p>
        <div role="status" aria-live="polite" className="run-status">
          {run ? (
            <>
              <strong>Session #{run.id} · {labels[run.state]}</strong>
              {run.message && <span>{run.message}</span>}
              {run.step !== undefined && <small>Step {run.step}</small>}
              {run.elapsed !== undefined && !inProgress(run) && <small>{run.elapsed.toLocaleString('en-US')} ms</small>}
            </>
          ) : <span>Ready</span>}
        </div>
      </div>
      <footer>
        <button onClick={start} disabled={inProgress(run)}>Run sample</button>
        <button className="secondary" onClick={cancel} disabled={run?.state !== 'computing'}>Cancel run</button>
      </footer>
    </section>
  )
}

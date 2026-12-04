import test from 'node:test'
import assert from 'node:assert/strict'
import { Playback, emptyPlayback } from '../src/core/playback/playback.ts'

function frame(stepId: number) { return { sessionId: 1, stepId, tensors: [] } }
function setup(stepMs?: number) {
  const acks: number[] = [], requests: number[] = [], shown: number[] = []
  const view = { state: emptyPlayback }
  const player = new Playback(f => shown.push(f.stepId), state => { view.state = state },
    step => acks.push(step), step => requests.push(step), stepMs)
  return { player, view, acks, requests, shown }
}

test('500 small steps replay locally and a final-only preview starts at its actual step', () => {
  const { player, view, shown, requests } = setup()
  for (let id = 0; id < 503; id++) player.append(frame(id), false)
  player.finish()
  assert.deepEqual(view.state.available, [[3, 502]])
  player.seek(3)
  player.step(-1)
  player.seek(2)
  assert.equal(shown.at(-1), 3)
  player.step(1)
  assert.equal(shown.at(-1), 4)
  assert.deepEqual(requests, [])
  player.reset()
  player.append(frame(40), false)
  player.finish()
  assert.deepEqual([view.state.first, view.state.latest, view.state.cursor], [40, 40, 40])
})

test('a plugin can pace its iterations at the selected playback speed', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const { player, acks } = setup(600)
  player.reset(true)
  player.append(frame(0), false)
  player.setSpeed(2)
  t.mock.timers.tick(299)
  assert.deepEqual(acks, [])
  t.mock.timers.tick(1)
  assert.deepEqual(acks, [0])
  player.pause()
})

test('heavy seeks coalesce, ignore superseded replies and lock evicted steps', () => {
  const { player, view, requests, shown, acks } = setup()
  for (let id = 0; id < 5; id++) player.append(frame(id), true)
  player.seek(1)
  player.seek(2)
  player.snapshot(1, frame(1))
  assert.deepEqual(requests, [1, 2])
  assert.deepEqual(shown, [0])
  player.snapshot(2, frame(2))
  assert.deepEqual(shown, [0, 2])
  player.window([2, 4])
  player.seek(0)
  player.step(-1)
  assert.deepEqual(view.state.available, [[2, 4]])
  player.seek(3)
  player.snapshot(3, null)
  assert.deepEqual(view.state.available, [[2, 2], [4, 4]])
  assert.equal(view.state.target, 2)
  assert.deepEqual(acks, [])
})

test('pausing holds ACK, manual forward releases once and speed sets the replay clock', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const { player, view, acks, shown } = setup()
  player.reset(true)
  player.append(frame(0), false)
  player.pause()
  t.mock.timers.tick(600)
  assert.deepEqual(acks, [])
  player.step(1)
  player.step(1)
  assert.deepEqual(acks, [0])
  player.append(frame(1), false)
  assert.equal(view.state.cursor, 1)
  player.play()
  player.setSpeed(4)
  t.mock.timers.tick(29)
  assert.deepEqual(acks, [0])
  t.mock.timers.tick(1)
  assert.deepEqual(acks, [0, 1])
  player.pause()
  player.append(frame(2), false)
  assert.equal(view.state.cursor, 1)
  player.step(1)
  player.step(1)
  player.finish()
  player.play()
  t.mock.timers.tick(30)
  t.mock.timers.tick(30)
  t.mock.timers.tick(30)
  assert.deepEqual(shown, [0, 1, 2, 0, 1, 2])
  assert.equal(view.state.playing, false)
})

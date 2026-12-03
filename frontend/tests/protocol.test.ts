import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import test from 'node:test'
import { fileURLToPath } from 'node:url'
import { decodeFrame, decodeSessionFrame } from '../src/core/protocol/protocol.ts'

type TensorCase = { id: number; dtype: string; shape: number[]; minmax?: number[]; values: number[] }
type FrameCase = { session: number; step: number; ids: number[]; offsets: number[]; hex?: string }
const fixtures: { tensors: TensorCase[]; frames: FrameCase[] } = JSON.parse(
  readFileSync(new URL('../../tests/fixtures/protocol-v2.json', import.meta.url), 'utf8'),
)
const backend = fileURLToPath(new URL('../../backend/', import.meta.url))
const windows = process.platform === 'win32'
const venv = join(backend, '.venv', windows ? 'Scripts/python.exe' : 'bin/python')
const python = existsSync(venv) ? venv : (windows ? 'python' : 'python3')
const frames: string[] = JSON.parse(execFileSync(python, ['tests/test_protocol.py', '--emit-frames'], {
  cwd: backend, env: { ...process.env, PYTHONPATH: backend }, encoding: 'utf8',
}))

function bufferFromHex(hex: string): ArrayBuffer {
  return Uint8Array.from(Buffer.from(hex, 'hex')).buffer
}

for (const [i, spec] of fixtures.frames.entries()) {
  test(`decode Python frame with ${spec.ids.length} tensor(s)`, () => {
    const buffer = bufferFromHex(frames[i])
    const frame = decodeFrame(buffer)
    assert.equal(frame.sessionId, spec.session)
    assert.equal(frame.stepId, spec.step)
    assert.deepEqual(frame.tensors.map(t => t.tensorId), spec.ids)
    for (const [index, tensor] of frame.tensors.entries()) {
      const sample = fixtures.tensors.find(item => item.id === tensor.tensorId)!
      assert.equal(tensor.dtype, sample.dtype)
      assert.deepEqual(tensor.shape, sample.shape)
      assert.deepEqual(tensor.minmax, sample.minmax)
      assert.deepEqual(Array.from(tensor.values), sample.values)
      const constructors = { u8: Uint8Array, u16: Uint16Array, f32: Float32Array }
      assert.equal(tensor.values.constructor, constructors[tensor.dtype])
      assert.equal(tensor.values.buffer, buffer)
      assert.equal(tensor.values.byteOffset, spec.offsets[index])
      assert.equal(tensor.values.byteOffset % 8, 0)
    }
  })
}

test('discard stale session tensors before decoding their payload', () => {
  const buffer = bufferFromHex(frames[0])
  const { session, step } = fixtures.frames[0]
  assert.equal(decodeSessionFrame(buffer, session)?.stepId, step)
  assert.equal(decodeSessionFrame(buffer, session + 1), null)
  new DataView(buffer).setUint8(20, 255)
  assert.equal(decodeSessionFrame(buffer, session + 1), null)
  assert.throws(() => decodeSessionFrame(buffer, session))
})

test('reject inconsistent frame lengths and descriptors', () => {
  const reference = bufferFromHex(fixtures.frames[0].hex!)
  assert.throws(() => decodeFrame(reference.slice(0, -8)))
  assert.throws(() => decodeFrame(reference.slice(0, -1)))
  assert.throws(() => decodeFrame(new Uint8Array([...new Uint8Array(reference), ...Array(8).fill(0)]).buffer))
  // Magic, version, count, dtype, rank, flags, header length, payload length, shape and both pads.
  for (const [offset, value] of [[0, 0], [2, 3], [4, 2], [20, 3], [21, 0], [22, 2],
                                 [24, 24], [28, 2], [32, 2], [44, 1], [49, 1]]) {
    const altered = reference.slice(0)
    new DataView(altered).setUint8(offset, value)
    assert.throws(() => decodeFrame(altered), `byte ${offset}`)
  }
})

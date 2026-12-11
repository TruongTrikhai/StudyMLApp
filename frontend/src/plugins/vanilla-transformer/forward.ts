import type { Frame } from '../../registry'
import reference from '../../../../tests/fixtures/transformer-reference.json'

export function tokenLabel(id: number, index: number) {
  return index + ' · ' + reference.vocabulary[id]
}

export function readForward(frame: Frame, prefixReplay = false) {
  function bytes(id: number) {
    const tensor = frame.tensors.find(item => item.tensorId === id)
    if (!tensor || !(tensor.values instanceof Uint8Array) || tensor.minmax) throw new Error('Invalid token or mask tensor.')
    return { shape: tensor.shape, values: tensor.values }
  }
  function tokens(id: number) {
    const { shape, values } = bytes(id)
    if (shape.length !== 1 || !shape[0] || values.some(token => token >= reference.vocabulary.length)) {
      throw new Error('Invalid Transformer token sequence.')
    }
    return Array.from(values)
  }
  function mask(id: number, rows: number, cols: number) {
    const { shape, values } = bytes(id)
    if (shape.length !== 2 || shape[0] !== rows || shape[1] !== cols || values.some(v => v > 1)) {
      throw new Error('Invalid Transformer mask.')
    }
    return values
  }
  function matrix(id: number, ...shape: number[]) {
    const tensor = frame.tensors.find(item => item.tensorId === id)
    if (!(tensor?.values instanceof Float32Array) || tensor.shape.length !== shape.length
      || shape.some((size, axis) => tensor.shape[axis] !== size) || !tensor.values.every(Number.isFinite)) {
      throw new Error('Invalid Transformer output.')
    }
    return tensor.values
  }
  const source = tokens(1), decoder = tokens(2)
  const s = source.length, t = decoder.length, width = reference.config.width
  if (prefixReplay && t !== frame.stepId + 1) throw new Error('Decoder prefix length differs from its playback step.')
  const masks = { encoder: mask(3, s, s), decoder: mask(4, t, t), cross: mask(5, t, s) }
  const outputs = {
    encoder_memory: matrix(6, s, width), decoder_hidden: matrix(7, t, width),
    logits: matrix(8, t, reference.vocabulary.length),
  }
  const heads = reference.config.heads, headWidth = width / heads
  function perHead(start: number, queryCount: number, keyCount: number) {
    return {
      heads, headWidth, queryCount, keyCount,
      q: matrix(start, heads, queryCount, headWidth), k: matrix(start + 1, heads, keyCount, headWidth),
      v: matrix(start + 2, heads, keyCount, headWidth), weights: matrix(start + 3, heads, queryCount, keyCount),
    }
  }
  const attention = frame.tensors.some(item => item.tensorId >= 9 && item.tensorId <= 20)
    ? { encoder: perHead(9, s, s), decoder: perHead(13, t, t), cross: perHead(17, t, s) } : null
  const expectedDecoder = prefixReplay ? reference.decoder_ids.slice(0, t) : reference.decoder_ids
  const sameTokens = source.join(',') === reference.source_ids.join(',') && decoder.join(',') === expectedDecoder.join(',')
  const sameMasks = (Object.keys(masks) as (keyof typeof masks)[]).every(key => {
    const expected = reference.masks[key].slice(0, key === 'encoder' ? s : t)
      .flatMap(row => row.slice(0, key === 'decoder' ? t : s))
    return expected.length === masks[key].length && masks[key].every((value, i) => value === expected[i])
  })
  let maxError = 0
  if (sameTokens) {
    for (const key of Object.keys(outputs) as (keyof typeof outputs)[]) {
      const expected = reference.outputs[key].slice(0, key === 'encoder_memory' ? s : t).flat()
      outputs[key].forEach((value, i) => { maxError = Math.max(maxError, Math.abs(value - expected[i])) })
    }
  }
  return { source, decoder, masks, outputs, attention, maxError: sameTokens ? maxError : null,
    matches: sameTokens && sameMasks && maxError <= reference.absolute_tolerance }
}

export type HeadAttention = NonNullable<ReturnType<typeof readForward>['attention']>['encoder']

export function attentionRow(data: HeadAttention, mask: Uint8Array, head: number, row: number) {
  const { headWidth, queryCount, keyCount } = data
  const queryOffset = (head * queryCount + row) * headWidth
  const queryVector = data.q.subarray(queryOffset, queryOffset + headWidth)
  const dots = Array.from({ length: keyCount }, (_, key) => {
    const keyOffset = (head * keyCount + key) * headWidth
    let dot = 0
    for (let i = 0; i < headWidth; i++) dot += queryVector[i] * data.k[keyOffset + i]
    return dot
  })
  const divisor = Math.sqrt(headWidth)
  const scaled = dots.map(dot => dot / divisor)
  const masked = scaled.map((value, key) => mask[row * keyCount + key] ? -Infinity : value)
  const max = Math.max(...masked)
  if (max === -Infinity) return null
  const numerators = masked.map(score => Math.exp(score - max))
  const sum = (values: number[]) => values.reduce((total, value) => total + value, 0)
  const denominator = sum(numerators)
  const computed = numerators.map(value => value / denominator)
  const contributions = computed.map((weight, key) => {
    const start = (head * keyCount + key) * headWidth
    return Array.from(data.v.subarray(start, start + headWidth), value => weight * value)
  })
  const output = Array.from({ length: headWidth }, (_, d) => sum(contributions.map(vector => vector[d])))
  const offset = (head * queryCount + row) * keyCount
  const recorded = Array.from(data.weights.subarray(offset, offset + keyCount))
  const maxError = Math.max(...computed.map((value, i) => Math.abs(value - recorded[i])))
  const computedSum = sum(computed), recordedSum = sum(recorded)
  const matches = maxError <= 1e-6 && Math.abs(computedSum - 1) <= 1e-6 && Math.abs(recordedSum - 1) <= 1e-6
    && masked.every((score, i) => score !== -Infinity || recorded[i] === 0)
  return { queryVector, dots, divisor, scaled, masked, max, numerators, denominator, contributions, output,
    computed, recorded, computedSum, recordedSum, maxError, matches }
}

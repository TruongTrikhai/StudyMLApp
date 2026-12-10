import type { Frame } from '../../registry'
import reference from '../../../../tests/fixtures/transformer-reference.json'

export function readForward(frame: Frame) {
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
  function matrix(id: number, rows: number, cols: number) {
    const tensor = frame.tensors.find(item => item.tensorId === id)
    if (!(tensor?.values instanceof Float32Array) || tensor.shape.length !== 2
      || tensor.shape[0] !== rows || tensor.shape[1] !== cols || !tensor.values.every(Number.isFinite)) {
      throw new Error('Invalid Transformer output.')
    }
    return tensor.values
  }
  const source = tokens(1), decoder = tokens(2)
  const s = source.length, t = decoder.length, width = reference.config.width
  const masks = { encoder: mask(3, s, s), decoder: mask(4, t, t), cross: mask(5, t, s) }
  const outputs = {
    encoder_memory: matrix(6, s, width), decoder_hidden: matrix(7, t, width),
    logits: matrix(8, t, reference.vocabulary.length),
  }
  const sameTokens = source.join(',') === reference.source_ids.join(',') && decoder.join(',') === reference.decoder_ids.join(',')
  const sameMasks = (Object.keys(masks) as (keyof typeof masks)[]).every(key => {
    const expected = reference.masks[key].flat()
    return expected.length === masks[key].length && masks[key].every((value, i) => value === expected[i])
  })
  let maxError = 0
  if (sameTokens) {
    for (const key of Object.keys(outputs) as (keyof typeof outputs)[]) {
      const expected = reference.outputs[key].flat()
      outputs[key].forEach((value, i) => { maxError = Math.max(maxError, Math.abs(value - expected[i])) })
    }
  }
  return { source, decoder, masks, outputs, maxError: sameTokens ? maxError : null,
    matches: sameTokens && sameMasks && maxError <= reference.absolute_tolerance }
}

const types = [
  { dtype: 'u8', view: Uint8Array },
  { dtype: 'u16', view: Uint16Array },
  { dtype: 'f32', view: Float32Array },
] as const

export interface DecodedTensor {
  tensorId: number
  dtype: typeof types[number]['dtype']
  shape: number[]
  minmax?: [number, number]
  values: Uint8Array | Uint16Array | Float32Array
}

function align8(length: number) {
  return Math.ceil(length / 8) * 8
}

function checkPadding(view: DataView, start: number, end: number) {
  for (let offset = start; offset < end; offset++) {
    if (view.getUint8(offset) !== 0) throw new Error('Invalid tensor padding')
  }
}

export function decodeSessionFrame(buffer: ArrayBuffer, activeId: number) {
  if (buffer.byteLength >= 16 && new DataView(buffer).getUint32(8, true) !== activeId) return null
  return decodeFrame(buffer)
}

export function decodeFrame(buffer: ArrayBuffer) {
  const view = new DataView(buffer)
  if (buffer.byteLength < 16 || buffer.byteLength % 8 !== 0) throw new Error('Invalid frame length')
  if (view.getUint16(0, true) !== 0x4d56 || view.getUint8(2) !== 2) throw new Error('Unknown frame format')
  const count = view.getUint16(4, true)
  if (count === 0 || view.getUint8(3) !== 0 || view.getUint16(6, true) !== 0) {
    throw new Error('Invalid frame header')
  }
  const sessionId = view.getUint32(8, true)
  const stepId = view.getUint32(12, true)
  const tensors: DecodedTensor[] = []
  let offset = 16

  for (let index = 0; index < count; index++) {
    if (offset + 16 > buffer.byteLength) throw new Error('Missing tensor header')
    const tensorId = view.getUint32(offset, true)
    const type = types[view.getUint8(offset + 4)]
    const rank = view.getUint8(offset + 5)
    const flags = view.getUint8(offset + 6)
    if (!type || rank < 1 || rank > 4 || flags > 1 || view.getUint8(offset + 7) !== 0) {
      throw new Error('Invalid tensor descriptor')
    }
    const headerSize = view.getUint32(offset + 8, true)
    const payloadSize = view.getUint32(offset + 12, true)
    const metadataSize = 16 + rank * 4 + (flags === 1 ? 8 : 0)
    const payloadOffset = offset + headerSize
    const nextOffset = payloadOffset + align8(payloadSize)
    if (headerSize !== align8(metadataSize) || nextOffset > buffer.byteLength) {
      throw new Error('Invalid tensor length')
    }

    const shape = Array.from({ length: rank }, (_, i) => view.getUint32(offset + 16 + i * 4, true))
    const elements = shape.reduce((total, dimension) => total * dimension, 1)
    if (elements * type.view.BYTES_PER_ELEMENT !== payloadSize) throw new Error('Tensor shape mismatch')
    let minmax: [number, number] | undefined
    if (flags === 1) {
      const rangeOffset = offset + 16 + rank * 4
      const low = view.getFloat32(rangeOffset, true)
      const high = view.getFloat32(rangeOffset + 4, true)
      if (!Number.isFinite(low) || !Number.isFinite(high) || low > high) throw new Error('Invalid tensor range')
      minmax = [low, high]
    }
    checkPadding(view, offset + metadataSize, payloadOffset)
    checkPadding(view, payloadOffset + payloadSize, nextOffset)
    // The studio's Chromium targets use little-endian TypedArrays.
    const values = new type.view(buffer, payloadOffset, elements)
    tensors.push({ tensorId, dtype: type.dtype, shape, minmax, values })
    offset = nextOffset
  }
  if (offset !== buffer.byteLength) throw new Error('Unexpected bytes after tensors')
  return { sessionId, stepId, tensors }
}

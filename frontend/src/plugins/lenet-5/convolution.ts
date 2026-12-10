import type { Frame } from '../../registry'

export interface Convolution {
  input: Float32Array
  weights: Float32Array
  bias: Float32Array
  preactivation: Float32Array
  channels: number
  height: number
  width: number
}

export function readConvolution(frame: Frame, ids: Record<string, number> | undefined,
  channels: number, outputs: number, height: number, width: number): Convolution {
  function floats(role: string, shape: number[]) {
    const tensor = frame.tensors.find(t => t.tensorId === ids?.[role])
    if (tensor?.dtype !== 'f32' || !(tensor.values instanceof Float32Array)
      || tensor.shape.join(',') !== shape.join(',') || !tensor.values.every(Number.isFinite)) {
      throw new Error('Invalid LeNet convolution tensor: ' + role)
    }
    return tensor.values
  }
  return {
    input: floats('input', [1, channels, height + 4, width + 4]),
    weights: floats('weights', [outputs, channels, 5, 5]), bias: floats('bias', [outputs]),
    preactivation: floats('preactivation', [1, outputs, height, width]), channels, height, width,
  }
}

export function inspectCell(conv: Convolution, outputChannel: number, row: number, col: number) {
  const inputHeight = conv.height + 4, inputWidth = conv.width + 4
  const slices = Array.from({ length: conv.channels }, (_, c) => {
    const offset = (outputChannel * conv.channels + c) * 25
    const weights = conv.weights.subarray(offset, offset + 25)
    const patch: number[] = []
    let sum = 0
    for (let y = 0; y < 5; y++) {
      for (let x = 0; x < 5; x++) {
        const value = conv.input[(c * inputHeight + row + y) * inputWidth + col + x]
        patch.push(value)
        sum += value * weights[5 * y + x]
      }
    }
    return { patch, weights, sum }
  })
  const bias = conv.bias[outputChannel]
  const sum = slices.reduce((total, s) => total + s.sum, 0)
  const reference = conv.preactivation[(outputChannel * conv.height + row) * conv.width + col]
  return { slices, sum, bias, reconstructed: sum + bias, reference }
}

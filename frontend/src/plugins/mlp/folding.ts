import type { DecodedTensor } from '../../core/protocol/protocol'

export type FoldStage = 'input' | 'hidden' | 'tanh' | 'output'
export interface FoldGeometry {
  inputs: DecodedTensor
  hidden: Float32Array
  output: Float32Array
}

// Each row of a weight matrix ends with the unit's bias.
function affine(input: number[], weights: Float32Array) {
  const stride = input.length + 1
  return Array.from({ length: weights.length / stride }, (_, row) => {
    const offset = row * stride
    return input.reduce((sum, value, i) => sum + value * weights[offset + i], weights[offset + input.length])
  })
}

function mapPoint(input: number[], stage: FoldStage, geometry: FoldGeometry) {
  if (stage === 'input') return input
  const hidden = affine(input, geometry.hidden)
  if (stage === 'hidden') return hidden
  const activated = hidden.map(Math.tanh)
  return stage === 'tanh' ? activated : affine(activated, geometry.output)
}

export function foldingGrid(stage: FoldStage, geometry: FoldGeometry) {
  const inputs = geometry.inputs.values
  const axes = [0, 1].map(axis => {
    const coordinates = inputs.filter((_, i) => i % 2 === axis)
    const low = Math.min(...coordinates), high = Math.max(...coordinates)
    // Give a constant input dimension a visible neighborhood around its observed value.
    return low === high ? [low - 1, high + 1] : [low, high]
  })
  const intervals = 20
  const axisValue = ([lo, hi]: number[], step: number) => lo + (hi - lo) * step / intervals
  const rows = Array.from({ length: intervals + 1 }, (_, y) =>
    Array.from({ length: intervals + 1 }, (_, x) =>
      mapPoint([axisValue(axes[0], x), axisValue(axes[1], y)], stage, geometry)))
  // Draw every other row and column, keeping the intermediate vertices along each curve.
  const lines = []
  for (let i = 0; i <= intervals; i += 2) {
    lines.push(rows[i], rows.map(row => row[i]))
  }
  return lines
}

// Orthographic view of units 1–3 at a fixed elevation and a user-controlled azimuth.
export function projectPoint(vector: number[], azimuth: number | null) {
  const [x, y = 0, z = 0] = vector
  if (azimuth === null) return [x, y]
  const angle = azimuth * Math.PI / 180
  const elevation = Math.PI / 7
  return [x * Math.cos(angle) + z * Math.sin(angle),
    y * Math.cos(elevation) + (z * Math.cos(angle) - x * Math.sin(angle)) * Math.sin(elevation)]
}

import type { Frame } from '../../registry'

export const format = (value: number) => String(Number(value.toFixed(5)))

export function readFit(frame: Frame, count: number) {
  function vector(id: number, length: number) {
    const t = frame.tensors.find(tensor => tensor.tensorId === id)
    if (!t || !(t.values instanceof Float32Array) || t.shape.length !== 1 || t.shape[0] !== length
        || !t.values.every(Number.isFinite)) {
      throw new Error('Invalid regression result.')
    }
    return t.values
  }
  const [intercept, mse, alpha] = vector(3, 3)
  return { weights: vector(1, 2), baseline: vector(2, 2), intercept, mse, alpha, predictions: vector(4, count) }
}

// Add feature j's contribution back to the residual to recover its coordinate update score.
export function coordinateScores(data: number[][], fit: Pick<ReturnType<typeof readFit>, 'weights' | 'predictions'>) {
  return [0, 1].map(j => {
    const mean = data.reduce((sum, row) => sum + row[j], 0) / data.length
    return data.reduce((sum, row, i) => {
      const x = row[j] - mean
      return sum + x * (row[2] - fit.predictions[i] + x * fit.weights[j])
    }, 0) / data.length
  })
}

type Pair = ArrayLike<number>

// The equivalent constraint is tight at the returned solution. Alpha is a penalty, not a radius.
export function constraintGeometry(lasso: boolean, weights: Pair, baseline: Pair) {
  const radius = lasso ? Math.abs(weights[0]) + Math.abs(weights[1]) : Math.hypot(weights[0], weights[1])
  // Use the same axes for both models and every alpha. The baseline L1 norm bounds both fits.
  const extent = Math.max(Math.abs(baseline[0]) + Math.abs(baseline[1]), radius) || 1
  const magnitude = 10 ** Math.floor(Math.log10(extent))
  const tick = magnitude * [0.5, 1, 1.5, 2, 5].find(step => 2.4 * step * magnitude >= extent)!
  return { radius, tick }
}

// With a freely fitted intercept, excess squared error is (w - w_OLS)ᵀ Xcᵀ Xc (w - w_OLS).
// The eigenvectors of the centered Gram matrix orient the ellipse through the current fit.
export function errorContour(rows: number[][], weights: Pair, baseline: Pair) {
  const dx = weights[0] - baseline[0], dy = weights[1] - baseline[1]
  if (!dx && !dy) return null
  const xMean = rows.reduce((sum, row) => sum + row[0], 0) / rows.length
  const yMean = rows.reduce((sum, row) => sum + row[1], 0) / rows.length
  let a = 0, b = 0, c = 0
  for (const row of rows) {
    const x = row[0] - xMean, y = row[1] - yMean
    a += x * x
    b += x * y
    c += y * y
  }
  const spread = Math.hypot(a - c, 2 * b)
  const high = (a + c + spread) / 2, low = (a + c - spread) / 2
  if (low <= high * 1e-12) return null // A rank-deficient design has no closed ellipse.
  const excess = a * dx * dx + 2 * b * dx * dy + c * dy * dy
  return {
    rx: Math.sqrt(excess / high),
    ry: Math.sqrt(excess / low),
    angle: Math.atan2(2 * b, a - c) / 2,
  }
}

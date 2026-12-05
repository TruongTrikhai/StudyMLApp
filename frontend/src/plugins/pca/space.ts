import { Vector3 } from 'three'

export function pcaSpace(dataset: number[][], basis: ArrayLike<number>, scores: ArrayLike<number>) {
  const axes = [0, 3, 6].map(offset => new Vector3().fromArray(basis, offset))
  // The runner centers before packing float32. Its scores preserve small offsets
  // even when the wire mean and the original coordinates round differently.
  const feet = dataset.map((_, i) => axes[0].clone().multiplyScalar(scores[3 * i])
    .addScaledVector(axes[1], scores[3 * i + 1]))
  const points = feet.map((foot, i) => foot.clone().addScaledVector(axes[2], scores[3 * i + 2]))
  // One uniform scene scale preserves angles and perpendicular distances.
  const radius = points.reduce((max, point) => Math.max(max, point.length()), 0) || 1
  for (const point of points) point.divideScalar(radius)
  for (const foot of feet) foot.divideScalar(radius)
  const extent = [0, 0, 0]
  for (let i = 0; i < scores.length; i++) {
    extent[i % 3] = Math.max(extent[i % 3], Math.abs(scores[i]) / radius)
  }
  const halfSizes = extent.map(value => Math.max(0.28, value * 1.1))

  function positionAt(index: number, t: number, target: Vector3) {
    if (t === 1) return target.copy(feet[index])
    return target.lerpVectors(points[index], feet[index], t)
  }
  function coordinatesAt(index: number, t: number) {
    return new Vector3().fromArray(dataset[index]).addScaledVector(axes[2], -t * scores[3 * index + 2]).toArray()
  }
  return { axes, points, feet, halfSizes, positionAt, coordinatesAt }
}

export type PcaSpace = ReturnType<typeof pcaSpace>

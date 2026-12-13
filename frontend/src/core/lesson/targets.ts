export const targetColors = {
  slope: '#00725c',
  intercept: '#883a83',
  weights: '#6339a5',
  threshold: '#93490d',
  boundary: '#00725c',
  negativeMargin: '#6440a3',
  positiveMargin: '#a3450d',
  ridgeConstraint: '#225eab',
  lassoConstraint: '#753ca2',
  dbscanRadius: '#98600d',
  boostResidual: '#a34a0f',
  boostLeaf: '#07654b',
}
export type SceneTarget = keyof typeof targetColors

export function contourTarget(level: number): SceneTarget {
  if (level === 0) return 'boundary'
  return level < 0 ? 'negativeMargin' : 'positiveMargin'
}

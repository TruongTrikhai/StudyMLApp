import type { Preset } from '../../registry'

export default [{
  name: 'Linear Regression · 7 điểm trên y = 2x + 1',
  dataset: [[-3, -5], [-2, -3], [-1, -1], [0, 1], [1, 3], [2, 5], [3, 7]],
  camera: 'fit',
  legend: [
    { mark: 'point', label: 'Quan sát' },
    { mark: 'line', label: 'Dự đoán' },
    { mark: 'dashed', label: 'Nghiệm tham chiếu' },
  ],
}, {
  name: 'Logistic Regression · phân loại hai lớp',
  camera: 'fit',
  params: { mode: 'logistic' },
  dataset: [
    [-2, -1, 0], [-2, 1, 0], [-1, -2, 0], [0, -1, 0], [1, -2, 0],
    [-1, 2, 1], [0, 1, 1], [1, 0, 1], [2, 1, 1], [2, 2, 1],
  ],
  hyperparameters: [{ key: 'threshold', label: 'Ngưỡng phân lớp', min: 0.05, max: 0.95, step: 0.01, initial: 0.5 }],
  legend: [
    { mark: 'class-zero', label: 'Lớp 0' }, { mark: 'class-one', label: 'Lớp 1' },
    { mark: 'dashed', label: 'Biên quyết định' },
  ],
}] satisfies Preset[]

import type { Preset } from '../../registry'

const dataset: number[][] = []
for (let i = 0; i < 18; i++) {
  const t = Math.PI * (i + 0.15) / 17.3
  const jitter = 0.07 * Math.sin(3 * i)
  dataset.push([Math.cos(t) + jitter, Math.sin(t), 0])
  dataset.push([1 - Math.cos(t), 0.48 - Math.sin(t) + jitter, 1])
}

const common: Preset = {
  name: 'Two moons', dataset, camera: 'fit',
  legend: [
    { mark: 'class-zero', label: 'Class 0' }, { mark: 'class-one', label: 'Class 1' },
    { mark: 'support', label: 'Support vectors' }, { mark: 'line', label: 'Boundary f = 0' },
    { mark: 'dashed', label: 'Margins f = ±1' },
  ],
}
export default [
  { ...common, name: 'Linear SVM · two moons', params: { kernel: 'linear' } },
  { ...common, name: 'RBF SVM · two moons', params: { kernel: 'rbf' }, maxDatasetPoints: 3000,
    hyperparameters: [{ key: 'gamma', label: 'Gamma (γ)', min: 0.1, max: 8, step: 0.1, initial: 1 }] },
] satisfies Preset[]

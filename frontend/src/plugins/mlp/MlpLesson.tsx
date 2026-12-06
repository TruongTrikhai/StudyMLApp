import type { ReactNode } from 'react'
import { CodeLine } from '../../core/lesson/LessonPanel'
import type { FoldStage } from './folding'
import { coordinate, labels, useMlp } from './MlpContext'

export function LayerFormula({ stage, children }: { stage: FoldStage; children: ReactNode }) {
  const model = useMlp()
  const ready = !!model.checkpoint?.geometry
  return <button type="button" className="mlp-formula" disabled={!ready}
    aria-label={labels[stage]} aria-pressed={ready && model.stage === stage} onClick={() => model.selectStage(stage)}>
    <span>{labels[stage]}</span>{children}
  </button>
}

export function LayerCode({ stage, children }: { stage: FoldStage; children: ReactNode }) {
  const model = useMlp()
  return <CodeLine active={!!model.checkpoint?.geometry && model.stage === stage}
    stepLabel={model.checkpoint ? 'Epoch ' + model.checkpoint.epoch : undefined}>{children}</CodeLine>
}

function tuple(row: ArrayLike<number>) {
  return '(' + Array.from(row, coordinate).join(', ') + ')'
}

export function WorkedPoint() {
  const { checkpoint, stage, point, dataset } = useMlp()
  if (!checkpoint) return <p>Run the model to inspect a point at a recorded epoch.</p>
  if (!checkpoint.geometry) return <p>This checkpoint contains the recorded activations only.</p>

  const { geometry, layers } = checkpoint
  const x = geometry.inputs.values.subarray(2 * point, 2 * point + 2)
  const h = layers[0].activation.values[4 * point]
  const a = layers[1].activation.values.subarray(4 * point, 4 * point + 4)
  const logit = layers[2].activation.values[point]
  const bias = (value: number) => (value < 0 ? ' − ' : ' + ') + coordinate(Math.abs(value))
  let calculation: string, explanation: string
  switch (stage) {
    case 'input':
      calculation = 'r = ' + tuple(dataset[point].slice(0, 2)) + ' → x ≈ ' + tuple(x)
      explanation = 'Subtract each training-coordinate mean and divide by its standard deviation. A constant coordinate uses a divisor of 1. This centers and rescales the grid along each input axis.'
      break
    case 'hidden':
      calculation = 'h₁ ≈ ' + tuple(geometry.hidden.subarray(0, 2)) + ' · ' + tuple(x) + bias(geometry.hidden[2]) + ' ≈ ' + coordinate(h)
      explanation = 'The dot product multiplies matching coordinates and adds the products. Equal steps Δx along an input line always give equal steps WΔx in the hidden layer. The lines stay straight and evenly spaced. The bias shifts the whole grid.'
      break
    case 'tanh':
      calculation = 'a₁ = tanh(h₁) ≈ tanh(' + coordinate(h) + ') ≈ ' + coordinate(a[0])
      explanation = 'Each unit compresses large magnitudes toward −1 or +1. The local slope 1 − a₁² is about ' + coordinate(1 - a[0] ** 2) + ' here. Different slopes along a line can bend it and crowd its grid points together.'
      break
    case 'output':
      calculation = 'ℓ ≈ ' + tuple(geometry.output.subarray(0, 4)) + ' · ' + tuple(a) + bias(geometry.output[4]) + ' ≈ ' + coordinate(logit)
      explanation = 'The four activated coordinates combine into one logit. The grid lies on a single axis. The threshold at zero gives this point predicted class ' + Number(logit >= 0) + ', and its training label is ' + dataset[point][2] + '.'
      break
  }
  return <section className="mlp-example" aria-label="Worked point">
    <strong>Point {point + 1} · Epoch {checkpoint.epoch}</strong>
    <p className="mlp-substitution">{calculation}</p>
    <p>{explanation}</p>
  </section>
}

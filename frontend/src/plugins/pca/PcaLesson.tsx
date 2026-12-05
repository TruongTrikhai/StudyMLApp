import type { ReactNode } from 'react'
import { CodeLine } from '../../core/lesson/LessonPanel'
import { coordinate, percent, triple, usePca } from './PcaContext'
import type { Phase } from './PcaContext'

const steps = { center: 'Định tâm', project: 'Phép chiếu', variance: 'Tỷ lệ phương sai' } as const

export function PhaseControls() {
  const { phase, setPhase } = usePca()
  return <div className="pca-phases" role="group" aria-label="Khái niệm PCA">
    {(Object.keys(steps) as Phase[]).map(key => <button key={key} type="button"
      aria-pressed={key === phase} onClick={() => setPhase(key)}>{steps[key]}</button>)}
  </div>
}

export function Formula({ phase, children }: { phase: Phase; children: ReactNode }) {
  return phase === usePca().phase ? <>{children}</> : null
}

export function Substitution() {
  const { result, dataset, index, phase } = usePca()
  if (!result) return <p>Chạy mô hình để thay số từ bộ điểm đang chọn vào công thức.</p>
  const { mean, scores, space, variance, ratios } = result
  const point = dataset[index]
  let calculation: ReactNode
  if (phase === 'center') {
    const centered = point.map((v, j) => v - mean[j])
    calculation = <>Điểm {index + 1} có vectơ định tâm u = {triple(point)} − {triple(mean)} = {triple(centered)}.</>
  } else if (phase === 'project') {
    const [z1, z2, z3] = scores.subarray(3 * index, 3 * index + 3)
    calculation = <>Điểm {index + 1} có tọa độ trên mặt phẳng là ({coordinate(z1)}; {coordinate(z2)}).
      Trong hệ x, y, z, hình chiếu là {triple(space.coordinatesAt(index, 1))}. Khoảng cách từ điểm gốc đến mặt phẳng bằng |{coordinate(z3)}| = {coordinate(Math.abs(z3))}.</>
  } else if (ratios.some(r => r > 0)) {
    calculation = <>Phương sai theo PC1, PC2, PC3 lần lượt là {triple(variance)}.
      Mặt phẳng giữ lại {percent.format(ratios[0])} + {percent.format(ratios[1])} = {percent.format(ratios[0] + ratios[1])}.
      Phần bị bỏ theo PC3 là {percent.format(ratios[2])}.</>
  } else {
    calculation = <>Mọi điểm trùng nhau nên tổng phương sai bằng 0. Cả ba trục đều có phương sai bằng 0.</>
  }
  return <p className="pca-substitution">{calculation}</p>
}

export function PcaCode() {
  const { result, phase } = usePca()
  return <ol className="code-lines">
    <CodeLine active={!!result && phase === 'center'} stepLabel={steps.center}>Tính μ theo từng cột. Với mỗi điểm x, lấy u = x − μ.</CodeLine>
    <CodeLine>Phân rã SVD ma trận các hàng u. Lấy các trục v₁, v₂, v₃ theo phương sai giảm dần.</CodeLine>
    <CodeLine active={!!result && phase === 'project'} stepLabel={steps.project}>Tính zⱼ = u · vⱼ. Dựng hình chiếu bằng μ + z₁v₁ + z₂v₂.</CodeLine>
    <CodeLine active={!!result && phase === 'variance'} stepLabel={steps.variance}>Tính λⱼ từ các zⱼ của cả bộ điểm. Chia λ₁ + λ₂ cho tổng phương sai nếu tổng dương.</CodeLine>
  </ol>
}

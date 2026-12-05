import { createContext, useContext, useId, useState } from 'react'
import type { ComponentType, ReactNode } from 'react'
import type { LessonProps } from '../../registry'
import { targetColors } from './targets'
import type { SceneTarget } from './targets'
import 'katex/dist/katex.min.css'

const tabs = { intuition: 'Intuition', math: 'Math', code: 'Pseudocode' }
type Tab = keyof typeof tabs
interface Selection {
  target: SceneTarget | null
  visibleTargets?: SceneTarget[]
  onSelect: (target: SceneTarget | null) => void
}
const LessonContext = createContext<(Selection & { tab: Tab; step: number | null }) | null>(null)

export function LessonSection({ tab, when = true, children }: { tab: Tab; when?: boolean; children: ReactNode }) {
  const lesson = useContext(LessonContext)
  return when && lesson?.tab === tab ? <>{children}</> : null
}

export function MathLink({ target, label, children }: { target: SceneTarget; label: string; children: ReactNode }) {
  const lesson = useContext(LessonContext)!
  const visible = lesson.visibleTargets?.includes(target) ?? true
  const selected = visible && lesson.target === target
  const hint = visible ? label : 'This object is outside the plot or has not appeared at this step.'
  return <button type="button" className="math-link" aria-label={label} aria-pressed={selected}
    title={lesson.step === null ? 'Run the model to see this quantity on the plot.' : hint}
    disabled={lesson.step === null || !visible} style={{ color: targetColors[target] }}
    onClick={() => lesson.onSelect(selected ? null : target)}>{children}</button>
}

export function CodeLine({ active = false, stepLabel, children }: { active?: boolean; stepLabel?: string; children: ReactNode }) {
  const lesson = useContext(LessonContext)!
  return <li aria-current={active ? 'step' : undefined}>{children}{active && <small>{stepLabel ?? ('Step ' + lesson.step)}</small>}</li>
}

export function LessonPanel({ Lesson, preset, step, finalEpoch, target, visibleTargets, onSelect }: LessonProps & Selection & {
  Lesson: ComponentType<LessonProps>
}) {
  const [tab, setTab] = useState<Tab>('intuition')
  const id = useId()
  const keys = Object.keys(tabs) as Tab[]
  return <div className="lesson">
    <h3>Lesson</h3>
    <div className="lesson-tabs" role="tablist" aria-label="Lesson">{keys.map((key, i) =>
      <button key={key} id={id + key} type="button" role="tab" aria-selected={tab === key}
        tabIndex={tab === key ? 0 : -1} aria-controls={id + 'panel'} onClick={() => setTab(key)}
        onKeyDown={event => {
          const indices: Record<string, number> = { ArrowRight: (i + 1) % 3, ArrowLeft: (i + 2) % 3, Home: 0, End: 2 }
          const index = indices[event.key]
          if (index === undefined) return
          event.preventDefault()
          setTab(keys[index])
          document.getElementById(id + keys[index])?.focus()
        }}>{tabs[key]}</button>)}</div>
    <div id={id + 'panel'} role="tabpanel" tabIndex={0} aria-labelledby={id + tab}>
      <LessonContext.Provider value={{ tab, step, target, visibleTargets, onSelect }}>
        <Lesson preset={preset} step={step} finalEpoch={finalEpoch} />
      </LessonContext.Provider>
    </div>
  </div>
}

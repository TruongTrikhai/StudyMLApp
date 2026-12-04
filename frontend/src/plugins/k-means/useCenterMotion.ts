import { useLayoutEffect, useRef, useState } from 'react'

export function useCenterMotion(target: ArrayLike<number> | undefined, step: number | undefined, duration: number) {
  const [shown, setShown] = useState(target)
  const current = useRef(target)
  const previousStep = useRef(step)

  useLayoutEffect(() => {
    const start = current.current, last = previousStep.current
    previousStep.current = step
    function show(positions: typeof target) {
      current.current = positions
      setShown(positions)
    }
    // A seek across rounds is a snapshot. Animate only neighboring rounds in the same run.
    if (!start || !target || start.length !== target.length || last === undefined || step === undefined ||
        Math.abs(step - last) !== 1 || !duration || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      show(target)
      return
    }
    const from = start, end = target
    const started = performance.now()
    let pending = requestAnimationFrame(tick)
    function tick(now: number) {
      const t = Math.max(0, (now - started) / duration)
      if (t >= 1) {
        show(end)
        return
      }
      const positions = Float64Array.from(end, (value, i) => from[i] + (value - from[i]) * t)
      show(positions)
      pending = requestAnimationFrame(tick)
    }
    return () => cancelAnimationFrame(pending)
  }, [target, step, duration])

  return shown
}

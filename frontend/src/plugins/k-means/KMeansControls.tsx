import { useState } from 'react'
import { useKMeans } from './KMeansContext'
import { POINT_LIMIT } from './index'

export function Controls() {
  const { preset, edit } = useKMeans()
  const [seedText, setSeedText] = useState(String(preset.seed ?? 0))
  const seed = Number(seedText)
  const validSeed = seedText.trim() !== '' && Number.isInteger(seed) && seed >= 0 && seed <= 0xffffffff
  const k = Number(preset.params?.k ?? 2)
  const n = preset.dataset.length
  return <>
    <label><span>Number of clusters (K)<output htmlFor="kmeans-k">{k}</output></span>
      <input id="kmeans-k" aria-label="Number of clusters (K)" type="range" min={1} max={n} step={1} value={k}
        onChange={e => edit?.({ ...preset, params: { ...preset.params, k: Number(e.target.value) } })} />
    </label>
    <label>Initialization seed
      <input type="number" min={0} max={0xffffffff} step={1} required value={seedText} aria-invalid={!validSeed}
        onChange={e => {
          const input = e.currentTarget
          setSeedText(input.value)
          if (input.validity.valid && input.valueAsNumber !== preset.seed) edit?.({ ...preset, seed: input.valueAsNumber })
        }} onBlur={e => { if (!e.currentTarget.validity.valid) setSeedText(String(preset.seed)) }} />
    </label>
    {!validSeed && <small role="status">The seed must be an integer between 0 and 4,294,967,295.</small>}
    <small className="kmeans-count">{n.toLocaleString('en-US')} / {POINT_LIMIT.toLocaleString('en-US')} points</small>
  </>
}

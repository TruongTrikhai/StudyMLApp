import { useEffect, useRef } from 'react'
import { useLeNet } from './LeNetContext'

export default function InputImage({ footprint }: {
  footprint?: { row: number; col: number; size: number }
}) {
  const { preset, imageName } = useLeNet()
  const rows = preset.dataset
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const ctx = canvas.current?.getContext('2d')
    if (!ctx) return
    const image = ctx.createImageData(32, 32)
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) {
      const gray = rows[y - 2]?.[x - 2] ?? 0
      image.data.set([gray, gray, gray, 255], (y * 32 + x) * 4)
    }
    ctx.putImageData(image, 0, 0)
  }, [rows])
  return <figure className="lenet-input">
    <div className="lenet-image-plane">
      <canvas ref={canvas} width="32" height="32" role="img" aria-label="Padded grayscale input" />
      {footprint && <span className="lenet-footprint" aria-hidden="true" style={{
        top: footprint.row / 32 * 100 + '%', left: footprint.col / 32 * 100 + '%',
        width: footprint.size / 32 * 100 + '%', height: footprint.size / 32 * 100 + '%',
      }} />}
    </div>
    <figcaption><strong>Model input · {imageName}</strong><br />{footprint
      ? <>Outlined {footprint.size} × {footprint.size} receptive field on the padded image.
        <br />Rows {footprint.row}–{footprint.row + footprint.size - 1}, columns {footprint.col}–{footprint.col + footprint.size - 1}.</>
      : <>28 × 28 grayscale pixels with a 2-pixel black border.<br />Pixel values 0–255 map to −1 through +1.</>}</figcaption>
  </figure>
}

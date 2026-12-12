import seven from '../../../../tests/fixtures/lenet-seven.pgm?raw'
import zero from '../../../../tests/fixtures/lenet-zero.pgm?raw'
import type { Preset } from '../../registry'

export type LeNetPreset = Preset & { images?: Preset[] }

function digitPreset(digit: number, image: string): Preset {
  const [format, width, height, maxValue, ...pixels] = image.replace(/#[^\r\n]*/g, '').trim().split(/\s+/)
  const values = pixels.map(Number)
  if (format !== 'P2' || width !== '28' || height !== '28' || maxValue !== '255' || values.length !== 28 * 28
    || !values.every(v => Number.isInteger(v) && v >= 0 && v <= 255)) throw new Error('Invalid LeNet grayscale preset.')
  return {
    name: `Digit ${digit} · local grayscale image`, camera: 'fit', seed: 31, playback: false,
    inputDescription: 'One 28 × 28 grayscale image, pixel values 0–255.',
    dataset: Array.from({ length: 28 }, (_, row) => values.slice(row * 28, (row + 1) * 28)),
  }
}

const digits = [digitPreset(7, seven), digitPreset(0, zero)]
const pair: LeNetPreset = {
  name: 'Digit sequence · 7 → 0', camera: 'fit', seed: 31,
  inputDescription: 'Two 28 × 28 grayscale images, pixel values 0–255.',
  images: digits, dataset: digits.map(digit => digit.dataset.flat()),
  params: { input_mode: 'pair' }, playback: { label: 'Image history' },
}

export default [...digits, pair]

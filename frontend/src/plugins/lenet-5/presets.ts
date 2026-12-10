import image from '../../../../tests/fixtures/lenet-seven.pgm?raw'
import type { Preset } from '../../registry'

const [format, width, height, maxValue, ...pixels] = image.replace(/#[^\r\n]*/g, '').trim().split(/\s+/)
const values = pixels.map(Number)
if (format !== 'P2' || width !== '28' || height !== '28' || maxValue !== '255' || values.length !== 28 * 28
  || !values.every(v => Number.isInteger(v) && v >= 0 && v <= 255)) throw new Error('Invalid LeNet grayscale preset.')

export default [{
  name: 'Digit 7 · local grayscale image', camera: 'fit', seed: 31,
  dataset: Array.from({ length: 28 }, (_, row) => values.slice(row * 28, (row + 1) * 28)),
}] satisfies Preset[]

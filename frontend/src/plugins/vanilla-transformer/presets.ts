import reference from '../../../../tests/fixtures/transformer-reference.json'
import type { Preset } from '../../registry'

const fullPass: Preset = {
  name: 'Reverse three words · red fox runs', camera: 'fit', seed: reference.seed,
  dataset: [reference.source_ids, reference.decoder_ids], playback: false,
}
export default [fullPass, {
  ...fullPass, name: 'Replay decoder prefixes · red fox runs',
  params: { decoder_mode: 'prefixes' }, playback: { label: 'Decoder prefix history' },
}] satisfies Preset[]

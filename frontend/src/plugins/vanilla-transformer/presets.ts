import reference from '../../../../tests/fixtures/transformer-reference.json'
import type { Preset } from '../../registry'

export default [{
  name: 'Reverse three words · red fox runs', camera: 'fit', seed: reference.seed,
  dataset: [reference.source_ids, reference.decoder_ids],
}] satisfies Preset[]

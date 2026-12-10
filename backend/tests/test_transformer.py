import json
import unittest
from importlib import import_module
from pathlib import Path
from threading import Event

import numpy as np
import torch

from app.protocol import DType
from app.runners import load_runner


reference = json.loads((Path(__file__).resolve().parents[2] / "tests/fixtures/transformer-reference.json").read_text())
network = import_module("app.runners.vanilla-transformer")
Runner = load_runner("vanilla-transformer")
source = reference["source_ids"]
decoder = reference["decoder_ids"]
tolerance = reference["absolute_tolerance"]


def run(src, tgt, seed=reference["seed"]):
    packet, = Runner(Event(), seed=seed).steps([src, tgt], {})
    return {
        tensor.tensor_id: np.frombuffer(tensor.payload, {DType.U8: np.uint8, DType.F32: "<f4"}[tensor.dtype]).reshape(tensor.shape)
        for tensor in packet
    }


class TransformerTests(unittest.TestCase):
    def test_complete_cpu_reference_and_isolated_seed(self):
        rng = torch.random.get_rng_state()
        result = run(source, decoder)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertEqual(network.VOCABULARY, reference["vocabulary"])
        cfg = reference["config"]
        model = network.build_model(reference["seed"])
        for layer in (model.encoder, model.decoder):
            self.assertEqual(layer.self_attn.num_heads, cfg["heads"])
            self.assertEqual(layer.self_attn.embed_dim, cfg["width"])
            self.assertEqual(layer.linear1.out_features, cfg["feedforward_width"])
            self.assertEqual(layer.dropout.p, cfg["dropout"])
            self.assertFalse(layer.norm_first)
        self.assertEqual(sum(isinstance(m, torch.nn.TransformerEncoderLayer) for m in model.modules()), cfg["encoder_layers"])
        self.assertEqual(sum(isinstance(m, torch.nn.TransformerDecoderLayer) for m in model.modules()), cfg["decoder_layers"])
        self.assertEqual(set(result), set(range(1, 9)))
        for i, expected in enumerate((source, decoder, *(reference["masks"][k] for k in ("encoder", "decoder", "cross"))), 1):
            self.assertEqual(result[i].dtype, np.uint8)
            np.testing.assert_array_equal(result[i], expected)
        for i, key in enumerate(("encoder_memory", "decoder_hidden", "logits"), 6):
            self.assertEqual(result[i].dtype, np.float32)
            np.testing.assert_allclose(result[i], reference["outputs"][key], atol=tolerance, rtol=0)
        self.assertFalse(np.allclose(run(source, decoder, seed=37)[8], result[8]))

    def test_causality_source_padding_and_cross_attention(self):
        baseline = run(source, decoder)
        changed_future = run(source, [*decoder[:-1], 4])
        np.testing.assert_allclose(changed_future[8][:-1], baseline[8][:-1], atol=tolerance, rtol=0)
        self.assertFalse(np.allclose(changed_future[8][-1], baseline[8][-1]))
        without_pad = run(source[:-1], decoder)
        np.testing.assert_allclose(without_pad[6], baseline[6][:-1], atol=tolerance, rtol=0)
        np.testing.assert_allclose(without_pad[8], baseline[8], atol=tolerance, rtol=0)
        self.assertFalse(np.allclose(run([4, *source[1:]], decoder)[8], baseline[8]))
        np.testing.assert_array_equal(run(source, [1, 0, 3])[4], [[0, 1, 1], [0, 1, 1], [0, 1, 0]])

    def test_input_validation_and_cancel(self):
        for pair in ([[], decoder], [[0, 0], decoder], [source, [3]], [source, [1, 6]],
                     [[1.5], decoder], [source], [source, [1] * 33]):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                list(Runner(Event()).steps(pair, {}))
        with self.assertRaises(ValueError):
            list(Runner(Event()).steps([source, decoder], {"heads": 3}))
        stop = Event()
        stop.set()
        self.assertEqual(list(Runner(stop).steps([source, decoder], {})), [])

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


def tensor_arrays(packet):
    return {
        tensor.tensor_id: np.frombuffer(tensor.payload, {DType.U8: np.uint8, DType.F32: "<f4"}[tensor.dtype]).reshape(tensor.shape)
        for tensor in packet
    }


def run(src, tgt, seed=reference["seed"]):
    packet, = Runner(Event(), seed=seed).steps([src, tgt], {})
    return tensor_arrays(packet)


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
        self.assertEqual(set(result), set(range(1, 21)))
        for i, expected in enumerate((source, decoder, *(reference["masks"][k] for k in ("encoder", "decoder", "cross"))), 1):
            self.assertEqual(result[i].dtype, np.uint8)
            np.testing.assert_array_equal(result[i], expected)
        for i, key in enumerate(("encoder_memory", "decoder_hidden", "logits"), 6):
            self.assertEqual(result[i].dtype, np.float32)
            np.testing.assert_allclose(result[i], reference["outputs"][key], atol=tolerance, rtol=0)
        self.assertFalse(np.allclose(run(source, decoder, seed=37)[8], result[8]))

    def test_each_attention_head_reconstructs_probabilities_and_layer_output(self):
        for src, tgt in ((source, decoder), ([0, 4, 0], [1, 0, 3, 4]), ([3], [1])):
            result = run(src, tgt)
            model = network.build_model(reference["seed"])
            modules = (model.encoder.self_attn, model.decoder.self_attn, model.decoder.multihead_attn)
            original = {}

            def record(module, inputs, output):
                original[module] = ([value.numpy() for value in inputs], output[0].numpy())

            with torch.inference_mode():
                for module in modules:
                    module.register_forward_hook(record)
                model(torch.tensor(src), torch.tensor(tgt), *(torch.tensor(result[i], dtype=torch.bool) for i in (3, 4, 5)))

            for start, mask_id, module in zip((9, 13, 17), (3, 4, 5), modules, strict=True):
                with self.subTest(src=src, tgt=tgt, start=start):
                    q, k, v, weights = (result[i] for i in range(start, start + 4))
                    inputs, output = original[module]
                    w = np.split(module.in_proj_weight.detach().numpy(), 3)
                    b = np.split(module.in_proj_bias.detach().numpy(), 3)
                    for index, actual in enumerate((q, k, v)):
                        projection = inputs[index] @ w[index].T + b[index]
                        expected = projection.reshape(len(projection), module.num_heads, module.head_dim).transpose(1, 0, 2)
                        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
                    scores = q.astype(np.float64) @ k.astype(np.float64).transpose(0, 2, 1) / np.sqrt(module.head_dim)
                    blocked = result[mask_id].astype(bool)
                    scores[:, blocked] = -np.inf
                    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
                    np.testing.assert_allclose(weights, exp / exp.sum(axis=-1, keepdims=True), atol=1e-6, rtol=0)
                    np.testing.assert_array_equal(weights[:, blocked], 0)
                    np.testing.assert_allclose(weights.sum(axis=-1), 1, atol=1e-6, rtol=0)
                    joined = (weights @ v).transpose(1, 0, 2).reshape(len(tgt) if mask_id != 3 else len(src), -1)
                    reconstructed = joined @ module.out_proj.weight.detach().numpy().T + module.out_proj.bias.detach().numpy()
                    np.testing.assert_allclose(reconstructed, output, atol=1e-6, rtol=0)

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

    def test_replay_uses_each_decoder_prefix_and_preserves_causality(self):
        for src, tgt in ((source, decoder), ([4, 0, 3], [1, 0, 5]), ([3], [1])):
            with self.subTest(src=src, tgt=tgt):
                full = run(src, tgt)
                history = Runner(Event(), seed=reference["seed"]).steps([src, tgt], {"decoder_mode": "prefixes"})
                for length in range(1, len(tgt) + 1):
                    prefix = tensor_arrays(next(history))
                    self.assertFalse(torch.is_inference_mode_enabled())
                    standalone = run(src, tgt[:length])
                    self.assertEqual(prefix.keys(), standalone.keys())
                    for i in standalone:
                        np.testing.assert_array_equal(prefix[i], standalone[i])
                    for i in (7, 8):
                        np.testing.assert_allclose(prefix[i], full[i][:length], atol=tolerance, rtol=0)
                    future = np.triu(np.ones((length, length), dtype=bool), k=1)
                    np.testing.assert_array_equal(prefix[4][future], 1)
                    np.testing.assert_array_equal(prefix[16][:, future], 0)
                    np.testing.assert_allclose(prefix[16], full[16][:, :length, :length], atol=tolerance, rtol=0)
                    np.testing.assert_allclose(prefix[20], full[20][:, :length, :], atol=tolerance, rtol=0)
                self.assertIsNone(next(history, None))

    def test_input_validation_and_cancel(self):
        for pair in ([[], decoder], [[0, 0], decoder], [source, [3]], [source, [1, 6]],
                     [[1.5], decoder], [source], [source, [1] * 33]):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                list(Runner(Event()).steps(pair, {}))
        with self.assertRaises(ValueError):
            list(Runner(Event()).steps([source, decoder], {"heads": 3}))
        stop = Event()
        replay = Runner(stop).steps([source, decoder], {"decoder_mode": "prefixes"})
        next(replay)
        stop.set()
        self.assertIsNone(next(replay, None))
        self.assertEqual(list(Runner(stop).steps([source, decoder], {})), [])

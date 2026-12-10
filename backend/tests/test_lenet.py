import json
import unittest
from importlib import import_module
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from app.protocol import DType
from app.runners import load_runner


network = import_module("app.runners.lenet-5")
Runner = load_runner("lenet-5")
def read_digit(name):
    fixture = Path(__file__).resolve().parents[2] / f"tests/fixtures/lenet-{name}.pgm"
    tokens = " ".join(line.partition("#")[0] for line in fixture.read_text().splitlines()).split()
    assert tokens[:4] == ["P2", "28", "28", "255"]
    return np.array(tokens[4:], dtype=int).reshape(28, 28)


pixels = read_digit("seven")
cpu = torch.device("cpu")


def forward(rows, seed=31):
    (metadata, *_, scores), = Runner(Event(), seed=seed).steps(rows, {"device": "cpu"})
    info = json.loads(metadata.payload)
    assert scores.tensor_id == info["logits_id"] and scores.dtype == DType.F32
    return info, np.frombuffer(scores.payload, "<f4").reshape(scores.shape)


class LeNetTests(unittest.TestCase):
    def test_pair_matches_both_single_runs_and_detaches_hooks_before_each_yield(self):
        images = [pixels, read_digit("zero")]
        dataset = [image.flatten().tolist() for image in images]
        expected = [next(Runner(Event(), seed=31).steps(image.tolist(), {"device": "cpu"})) for image in images]
        model = network.build_model(31, cpu)
        counts = []
        def record_hooks(module, inputs):
            counts.append([len(layer._forward_hooks) for layer in module])

        with patch.object(network, "build_model", return_value=model) as build, model.register_forward_pre_hook(record_hooks):
            pair = Runner(Event(), seed=31).steps(dataset, {"device": "cpu", "input_mode": "pair"})
            for single in expected:
                self.assertEqual(next(pair), single)
                self.assertFalse(any(layer._forward_hooks for layer in model))
            self.assertIsNone(next(pair, None))
            build.assert_called_once_with(31, cpu)
        self.assertEqual(counts, [[1] * len(model)] * 2)

    def test_pair_cancellation_and_failed_forward_leave_no_hooks(self):
        dataset = [pixels.flatten().tolist(), read_digit("zero").flatten().tolist()]
        model = network.build_model(31, cpu)
        with patch.object(network, "build_model", return_value=model):
            stop = Event()
            pair = Runner(stop, seed=31).steps(dataset, {"device": "cpu", "input_mode": "pair"})
            next(pair)
            stop.set()
            with patch.object(model, "forward") as execute:
                self.assertIsNone(next(pair, None))
                execute.assert_not_called()
            self.assertFalse(any(layer._forward_hooks for layer in model))
            pair = Runner(Event(), seed=31).steps(dataset, {"device": "cpu", "input_mode": "pair"})
            next(pair)
            with patch.object(model.conv2, "forward", side_effect=RuntimeError("failed convolution")):
                with self.assertRaisesRegex(RuntimeError, "failed convolution"):
                    next(pair)
            self.assertFalse(any(layer._forward_hooks for layer in model))

    def test_padding_normalization_and_orientation(self):
        image = network.prepare_input(pixels.tolist(), cpu)
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(tuple(image.shape), (1, 1, 32, 32))
        expected = np.pad(pixels, 2) / 127.5 - 1
        np.testing.assert_allclose(image[0, 0].numpy(), expected, atol=1e-7)

    def test_layer_shapes_and_logits_against_reference_forward(self):
        rng = torch.random.get_rng_state()
        report, logits = forward(pixels.tolist())
        self.assertEqual(report["device"], "cpu")
        self.assertEqual([(l["name"], l["shape"]) for l in report["layers"]], [
            ("input", [1, 1, 32, 32]), ("conv1", [1, 6, 28, 28]), ("relu1", [1, 6, 28, 28]),
            ("pool1", [1, 6, 14, 14]), ("conv2", [1, 16, 10, 10]), ("relu2", [1, 16, 10, 10]),
            ("pool2", [1, 16, 5, 5]), ("flatten", [1, 400]), ("fc1", [1, 120]),
            ("relu3", [1, 120]), ("fc2", [1, 84]), ("relu4", [1, 84]), ("output", [1, 10]),
        ])
        with torch.inference_mode():
            model = network.build_model(31, cpu)
            x = torch.tensor(np.pad(pixels, 2) / 127.5 - 1, dtype=torch.float32)[None, None]
            for layer in (model.conv1, model.conv2):
                x = F.max_pool2d(F.relu(F.conv2d(x, layer.weight, layer.bias)), 2)
            x = x.flatten(1)
            for layer in (model.fc1, model.fc2):
                x = F.relu(F.linear(x, layer.weight, layer.bias))
            expected = F.linear(x, model.output.weight, model.output.bias)
        self.assertEqual(logits.shape, (1, 10))
        np.testing.assert_allclose(logits, expected.numpy(), atol=1e-6)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertFalse(np.allclose(logits, forward(pixels[:, ::-1].tolist())[1]))

    def test_six_spatial_maps_decode_within_half_a_step_of_pytorch(self):
        (metadata, *tensors), = Runner(Event(), seed=31).steps(pixels.tolist(), {"device": "cpu"})
        layers = [layer for layer in json.loads(metadata.payload)["layers"] if "tensor_id" in layer]
        by_id = {t.tensor_id: t for t in tensors}
        maps = [by_id[layer["tensor_id"]] for layer in layers]
        self.assertEqual([layer["name"] for layer in layers], ["conv1", "relu1", "pool1", "conv2", "relu2", "pool2"])
        self.assertEqual(len(by_id), len(tensors))
        with torch.inference_mode():
            model = network.build_model(31, cpu)
            x = network.prepare_input(pixels.tolist(), cpu)
            for layer, tensor in zip(layers, maps, strict=True):
                x = model.get_submodule(layer["name"])(x)
                reference = x.numpy()
                self.assertEqual((tensor.tensor_id, tensor.dtype, tensor.shape),
                                 (layer["tensor_id"], DType.U8, tuple(x.shape)))
                low, high = tensor.minmax
                self.assertEqual((low, high), (reference.min(), reference.max()))
                codes = np.frombuffer(tensor.payload, np.uint8).reshape(tensor.shape)
                decoded = low + codes.astype(np.float64) / 255 * (high - low)
                self.assertEqual((decoded.min(), decoded.max()), (low, high))
                np.testing.assert_allclose(decoded, reference, rtol=0, atol=(high - low) / 510 + 1e-12)
                h, w = x.shape[-2:]
                np.testing.assert_array_equal(layer["center_values"], reference[0, :, h // 2, w // 2])

    def test_exact_convolution_operands_reconstruct_every_output_before_relu(self):
        (metadata, *tensors), = Runner(Event(), seed=31).steps(pixels.tolist(), {"device": "cpu"})
        info = json.loads(metadata.payload)
        by_id = {t.tensor_id: t for t in tensors}
        self.assertEqual(set(info["convolutions"]), {"conv1", "conv2"})
        with torch.inference_mode():
            model = network.build_model(31, cpu)
            source = network.prepare_input(pixels.tolist(), cpu)
            for name in ("conv1", "conv2"):
                conv = model.get_submodule(name)
                expected = conv(source)
                exact = {}
                for role, reference in (("input", source), ("weights", conv.weight), ("bias", conv.bias),
                                        ("preactivation", expected)):
                    tensor = by_id[info["convolutions"][name][role]]
                    self.assertEqual(tensor.dtype, DType.F32)
                    exact[role] = np.frombuffer(tensor.payload, "<f4").reshape(tensor.shape)
                    np.testing.assert_array_equal(exact[role], reference.numpy())
                windows = np.lib.stride_tricks.sliding_window_view(exact["input"][0], (5, 5), axis=(1, 2))
                products = np.einsum("cyxij,ocij->oyx", windows, exact["weights"], dtype=np.float64)
                np.testing.assert_allclose(products + exact["bias"][:, None, None], exact["preactivation"][0],
                                           atol=2e-6, rtol=0)
                self.assertLess(expected.min().item(), 0)
                if name == "conv1":
                    source = F.max_pool2d(F.relu(expected), 2)

    def test_invalid_images_and_cancel(self):
        for rows in ([], [[0] * 28] * 27, [[0] * 29] * 28,
                     [[0] * 28] * 27 + [[0] * 27],
                     [[256] * 28] * 28, [[-1] * 28] * 28, [[0.5] * 28] * 28):
            with self.subTest(first=rows[:1]), self.assertRaises(ValueError):
                forward(rows)
        stopped = Event()
        stopped.set()
        self.assertEqual(list(Runner(stopped).steps([], {})), [])
        for malformed in ([], [[0] * 784], [[0] * 784, [0] * 783], [[0] * 784, [256] * 784]):
            with self.subTest(pair_rows=len(malformed)), self.assertRaises(ValueError):
                next(Runner(Event()).steps(malformed, {"device": "cpu", "input_mode": "pair"}))

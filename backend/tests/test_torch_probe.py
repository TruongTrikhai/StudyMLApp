import json
import unittest
from threading import Event
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from app.protocol import DType
from app.runners import load_runner
from app.torch_runtime import capture_activations


Runner = load_runner("torch-probe")
SAMPLE = [[2, 1], [-1, 3]]


class TorchProbeTests(unittest.TestCase):
    def test_device_and_activations_for_one_forward_pass(self):
        auto = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        for params, expected in [({}, auto), ({"device": "cpu"}, "cpu")]:
            with self.subTest(device=expected):
                frame, = Runner(Event()).steps(SAMPLE, params)
                header, *tensors = frame
                self.assertEqual((header.tensor_id, header.dtype, header.shape), (0, DType.U8, (len(header.payload),)))
                info = json.loads(header.payload)
                self.assertEqual(torch.device(info["device"]).type, expected)
                if expected == "cuda":
                    self.assertEqual(info["device_name"], torch.cuda.get_device_name(torch.device(info["device"])))
                self.assertEqual(info["version"], torch.__version__)
                self.assertEqual(info["input_shape"], [2, 2])
                self.assertEqual(info["layers"], [
                    {"name": "hidden", "module": "Linear", "call": 1, "tensor_id": 1},
                    {"name": "relu", "module": "ReLU", "call": 1, "tensor_id": 2},
                    {"name": "output", "module": "Linear", "call": 1, "tensor_id": 3},
                ])
                self.assertEqual([(t.tensor_id, t.dtype, t.shape) for t in tensors], [
                    (1, DType.F32, (2, 3)), (2, DType.F32, (2, 3)), (3, DType.F32, (2, 1)),
                ])
                values = [np.frombuffer(t.payload, "<f4").reshape(t.shape).tolist() for t in tensors]
                self.assertEqual(values, [[[2, 1, 3], [-1, 3, 2]], [[2, 1, 3], [0, 3, 2]], [[1], [4]]])

    def test_heatmap_bytes_preserve_shape_range_and_row_order(self):
        def activations(points):
            frame, = Runner(Event()).steps(points, {"device": "cpu", "activation_encoding": "u8"})
            return [(t.dtype, t.shape, t.minmax, list(t.payload)) for t in frame[1:]]

        self.assertEqual(activations(SAMPLE), [
            (DType.U8, (2, 3), (-1, 3), [191, 128, 255, 0, 255, 191]),
            (DType.U8, (2, 3), (0, 3), [170, 85, 255, 0, 255, 170]),
            (DType.U8, (2, 1), (1, 4), [0, 255]),
        ])
        self.assertEqual(activations([[0, 0]])[-1], (DType.U8, (1, 1), (0, 0), [0]))

    def test_shared_layer_and_in_place_activation(self):
        shared = nn.Identity()
        model = nn.Sequential(shared, nn.ReLU(inplace=True), shared)
        for _ in range(2):
            with capture_activations(model) as calls:
                model(torch.tensor([[-2., 3.]]))
            self.assertEqual([(c.name, c.call) for c in calls], [("0", 1), ("1", 1), ("0", 2)])
            self.assertEqual(np.frombuffer(calls[0].activation.payload, "<f4").tolist(), [-2, 3])
            model(torch.ones(1, 2))
            self.assertEqual(len(calls), 3)

    def test_auto_falls_back_to_cpu_when_accelerators_are_unavailable(self):
        with (patch.object(torch.cuda, "is_available", return_value=False),
              patch.object(torch.backends.mps, "is_available", return_value=False)):
            frame, = Runner(Event()).steps(SAMPLE, {})
            self.assertEqual(json.loads(frame[0].payload)["device"], "cpu")
            for device in ("cuda", "mps"):
                with self.subTest(device=device), self.assertRaises(ValueError):
                    list(Runner(Event()).steps(SAMPLE, {"device": device}))

    def test_failed_forward_releases_hooks(self):
        model = nn.Sequential(nn.Identity(), nn.Linear(2, 1))
        with self.assertRaises(RuntimeError):
            with capture_activations(model) as calls:
                model(torch.ones(1, 3))
        model(torch.ones(1, 2))
        self.assertEqual([c.name for c in calls], ["0"])
        self.assertFalse(any(layer._forward_hooks for layer in model))

    def test_invalid_inputs_and_cancel(self):
        for data in ([], [[1]], [[float("nan"), 1]], [[3e38, 3e38]]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                list(Runner(Event()).steps(data, {"device": "cpu"}))
        with self.assertRaises(ValueError):
            list(Runner(Event()).steps(SAMPLE, {"device": "unknown"}))
        stopped = Event()
        stopped.set()
        self.assertEqual(list(Runner(stopped).frames(1, SAMPLE, {})), [])

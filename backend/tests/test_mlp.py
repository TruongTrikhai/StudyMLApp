import json
import unittest
from pathlib import Path
from threading import Event

import numpy as np
import torch

from app.protocol import DType, pack_frame
from app.runners import load_runner
from app.session import LIGHT_FRAME_BYTES


SAMPLE = json.loads((Path(__file__).resolve().parents[2] / "tests/fixtures/mlp-xor.json").read_text())
Runner = load_runner("mlp")
DATA = SAMPLE["dataset"]
OPTIONS = {**SAMPLE["params"], "device": "cpu"}


def values(tensor):
    return np.frombuffer(tensor.payload, "<f4").reshape(tensor.shape)


class MlpTests(unittest.TestCase):
    def test_checkpoints_match_their_layer_outputs_and_loss(self):
        labels = np.array([row[2] for row in DATA])
        xy = np.asarray(DATA)[:, :2]
        frames = list(Runner(Event(), seed=SAMPLE["seed"]).steps(DATA, OPTIONS))
        epochs = list(range(0, 81, 10))
        self.assertEqual(len(frames), len(epochs))
        losses = []
        for i, frame in enumerate(frames):
            self.assertEqual([(t.tensor_id, t.dtype, t.shape) for t in frame], [
                (0, DType.F32, (i + 1, 2)), (1, DType.F32, (16, 4)),
                (2, DType.F32, (16, 4)), (3, DType.F32, (16, 1)), (4, DType.F32, (16, 2)),
                (5, DType.F32, (4, 3)), (6, DType.F32, (1, 5)),
            ])
            history, hidden, activated, output, inputs, w1, w2 = map(values, frame)
            np.testing.assert_allclose(inputs, (xy - xy.mean(axis=0)) / xy.std(axis=0), atol=1e-6)
            np.testing.assert_allclose(hidden, inputs @ w1[:, :2].T + w1[:, 2], atol=1e-6)
            np.testing.assert_allclose(activated, np.tanh(hidden), atol=1e-6)
            np.testing.assert_allclose(output, activated @ w2[:, :4].T + w2[:, 4], atol=1e-6)
            logits = output[:, 0].astype(np.float64)
            losses.append(np.logaddexp(0, np.where(labels == 1, -logits, logits)).mean())
            np.testing.assert_allclose(history[:, 1], losses, atol=1e-6)
            np.testing.assert_array_equal(history[:, 0], epochs[:i + 1])
        self.assertLess(losses[-1], 0.05)
        np.testing.assert_array_equal(logits >= 0, labels)

    def test_cancel_and_restart_isolated_from_another_seed(self):
        params = {**OPTIONS, "epochs": 7, "record_every": 3}
        stopped = Event()
        state = torch.random.get_rng_state()
        old = Runner(stopped, seed=28).steps(DATA, params)
        first, second = next(old), next(old)
        other = Runner(Event(), seed=1).steps(DATA, params)
        self.assertNotEqual(first[1].payload, next(other)[1].payload)
        stopped.set()
        self.assertEqual(list(old), [])
        restarted = list(Runner(Event(), seed=28).steps(DATA, params))
        self.assertEqual(restarted[:2], [first, second])
        self.assertEqual([int(values(frame[0])[-1, 0]) for frame in restarted], [0, 3, 6, 7])
        self.assertEqual(len(list(other)), 3)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_recording_interval_does_not_change_training(self):
        def run(stride):
            params = {**OPTIONS, "epochs": 7, "record_every": stride}
            return list(Runner(Event(), seed=28).steps(DATA, params))
        dense, sparse = run(1), run(20)
        self.assertEqual(len(dense), 8)
        self.assertEqual(len(sparse), 2)
        self.assertEqual(dense[-1][1:], sparse[-1][1:])
        np.testing.assert_array_equal(values(dense[-1][0])[[0, -1]], values(sparse[-1][0]))

    def test_dense_preset_keeps_all_layer_views_in_lightweight_replay(self):
        for step, frame in enumerate(Runner(Event(), seed=28).steps(DATA, {**OPTIONS, "record_every": 1})):
            self.assertLessEqual(len(pack_frame(1, step, frame)), LIGHT_FRAME_BYTES)
        self.assertEqual(step, 80)

    def test_invalid_inputs_and_pre_cancelled_run(self):
        for data, params in [([], {}), ([[0, 0, 0], [1, 1, 0]], {}), ([[0, 0, 0], [1, 1, 2]], {}),
                             ([[1e60, 0, 0], [1, 1, 1]], {}), (DATA, {"record_every": 0})]:
            with self.subTest(data=data[:1], params=params), self.assertRaises(ValueError):
                list(Runner(Event()).steps(data, params))
        stopped = Event()
        stopped.set()
        self.assertEqual(list(Runner(stopped).steps(DATA, OPTIONS)), [])

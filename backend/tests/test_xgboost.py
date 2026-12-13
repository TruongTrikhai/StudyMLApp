import json
import unittest
from pathlib import Path
from threading import Event

import numpy as np
from xgboost import XGBRegressor

from app.protocol import DType
from app.runners import load_runner


SAMPLES = json.loads((Path(__file__).resolve().parents[2] / "tests/fixtures/xgboost.json").read_text())


def unpack(frame):
    return [np.frombuffer(t.payload, dtype="<f4") for t in frame]


def reference_stump(x, residual, rate):
    """Exhaust every distinct cut on the small presets, independently of XGBoost."""
    cuts = np.unique(x)[1:]
    left = x[None, :] < cuts[:, None]
    right = ~left
    # With squared error, unit weights and lambda = 1, the parent score
    # is constant across cuts. Keep the lowest cut on a numerical tie.
    scores = sum((side @ residual) ** 2 / (side.sum(axis=1) + 1) for side in (left, right))
    best = np.flatnonzero(scores.max() - scores <= 1e-10)[0]
    changes = [rate * residual[side].sum() / (side.sum() + 1) for side in (left[best], right[best])]
    return [cuts[best], *changes], np.where(left[best], *changes)


class BoostingTests(unittest.TestCase):
    def setUp(self):
        self.stop = Event()
        self.runner = load_runner("xgboost")(self.stop)

    def test_all_rounds_match_exhaustive_splits_and_separately_fitted_model(self):
        for name, rows in SAMPLES.items():
            x, y = np.asarray(rows, dtype=np.float64).T
            for tenth in range(1, 11):
                rate = tenth / 10
                ref = XGBRegressor(n_estimators=12, max_depth=1, reg_lambda=1, learning_rate=rate,
                                   objective="reg:squarederror", tree_method="hist", base_score=float(y.mean()),
                                   random_state=0, n_jobs=1).fit(x[:, None], y)
                expected = np.full_like(y, y.mean())
                frames = list(self.runner.steps(rows, {"rounds": 12, "learning_rate": rate}))
                self.assertEqual(len(frames), 13)
                for t, frame in enumerate(frames[1:], 1):
                    with self.subTest(preset=name, rate=rate, tree=t):
                        prediction, previous, residual, stats, tree = unpack(frame)
                        stump, change = reference_stump(x, y - expected, rate)
                        np.testing.assert_allclose(previous, expected, atol=2e-6, rtol=0)
                        expected += change
                        np.testing.assert_allclose(tree, stump, atol=2e-6, rtol=0)
                        np.testing.assert_allclose(prediction, expected, atol=2e-6, rtol=0)
                        np.testing.assert_allclose(residual, y - expected, atol=2e-6, rtol=0)
                        self.assertAlmostEqual(stats[2], np.sqrt(np.mean((y - expected) ** 2)), delta=2e-6)
                        batch = ref.predict(x[:, None], iteration_range=(0, t))
                        np.testing.assert_allclose(prediction, batch, atol=2e-6, rtol=0)

    def test_mean_then_one_tree_per_step(self):
        for name, rows in SAMPLES.items():
            x, y = np.asarray(rows).T
            for rate in [0.1, 0.5, 1.0]:
                with self.subTest(preset=name, rate=rate):
                    params = {"learning_rate": rate, "rounds": 12}
                    frames = list(self.runner.steps(rows, params))
                    self.assertEqual(len(frames), 13)
                    previous = np.full(len(rows), y.mean())
                    last_error = np.inf
                    for t, frame in enumerate(frames):
                        self.assertEqual([v.tensor_id for v in frame], [1, 2, 3, 4, 5])
                        self.assertTrue(all(v.dtype == DType.F32 for v in frame))
                        current, prior, residual, stats, tree = unpack(frame)
                        np.testing.assert_array_equal(prior, previous)
                        if t == 0:
                            self.assertEqual(tree.size, 0)
                            np.testing.assert_array_equal(current, previous)
                        else:
                            if tree.size == 1:
                                change = tree[0]
                            else:
                                split, left, right = tree
                                change = np.where(x < split, left, right)
                            np.testing.assert_allclose(current, previous + change, atol=1e-6)
                        np.testing.assert_allclose(residual, y - current, atol=1e-6)
                        np.testing.assert_allclose(stats, [12, rate, np.sqrt(np.mean((y - current)**2))], atol=1e-6)
                        self.assertLessEqual(stats[2], last_error + 1e-6)
                        previous, last_error = current, stats[2]

    def test_released_slider_returns_same_final_step_as_playback(self):
        rows = SAMPLES["steps"]
        def run(rate, preview):
            return list(self.runner.frame_steps(1, rows, {"rounds": 3, "learning_rate": rate}, final_only=preview))
        full = run(0.5, False)
        self.assertEqual([step for step, _ in full], [0, 1, 2, 3])
        self.assertEqual(run(0.5, True), full[-1:])
        self.assertNotEqual(run(0.1, True), full[-1:])

    def test_constant_target_at_limit_needs_no_split(self):
        start, end = self.runner.steps([[0, 3]] * 5000, {"rounds": 1})
        prediction, _, residual, stats, tree = unpack(end)
        np.testing.assert_array_equal(prediction, unpack(start)[0])
        self.assertTrue(np.all(prediction == 3) and not residual.any())
        self.assertEqual(stats[2], 0)
        np.testing.assert_array_equal(tree, [0])

    def test_validation_and_cancellation(self):
        for rows in ([], [[0, 1]], [[0], [1]], [[0, 1], [1, np.inf]], [[0, np.nan], [1, 2]],
                     [[1e39, 1], [0, 3]], [[0, 1]] * 5001):
            with self.assertRaises(ValueError):
                list(self.runner.steps(rows, {}))
        for params in ({"rounds": 0}, {"rounds": True}, {"rounds": 13}, {"rounds": 1.5},
                       {"learning_rate": 0}, {"learning_rate": 1.1}, {"learning_rate": np.nan}, {"other": 0}):
            with self.assertRaises(ValueError):
                list(self.runner.steps(SAMPLES["peak"], params))
        steps = self.runner.steps(SAMPLES["peak"], {})
        next(steps)
        next(steps)
        self.stop.set()
        self.assertEqual(list(steps), [])
        self.assertEqual(list(self.runner.steps(SAMPLES["steps"], {})), [])

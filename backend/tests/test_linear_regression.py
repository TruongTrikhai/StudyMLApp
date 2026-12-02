import unittest
from threading import Event

import numpy as np

from app.runners import load_runner


class LinearRegressionTests(unittest.TestCase):
    def setUp(self):
        self.stop = Event()
        self.runner = load_runner("linear-regression")(self.stop)

    def test_steps_agree_with_predictions_loss_and_least_squares(self):
        for dataset in [
            [[x, 2 * x + 1] for x in range(-3, 4)],
            [[3, -7], [5, -11], [7, -13], [8, -17]],
        ]:
            with self.subTest(dataset=dataset):
                x, y = np.array(dataset).T
                reference = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)[0]
                rows = list(self.runner.steps(dataset, {}))
                self.assertEqual(len(rows), 41)
                previous_loss = float("inf")
                for predictions, metrics in rows:
                    pred = np.frombuffer(predictions.payload, dtype="<f4")
                    w, b, loss = np.frombuffer(metrics.payload, dtype="<f4")
                    np.testing.assert_allclose(pred, w * x + b, atol=2e-6)
                    np.testing.assert_allclose(loss, np.mean((pred - y) ** 2), rtol=1e-5, atol=1e-7)
                    self.assertLessEqual(loss, previous_loss + 1e-7)
                    previous_loss = loss
                np.testing.assert_allclose([w, b], reference, atol=2e-6)

    def test_constant_feature_and_cancellation(self):
        values = [[4, 3], [4, 7]]
        steps = self.runner.steps(values, {"learning_rate": 0.5, "epochs": 2})
        next(steps)
        _, metrics = next(steps)
        np.testing.assert_allclose(np.frombuffer(metrics.payload, dtype="<f4"), [0, 5, 4])
        self.stop.set()
        self.assertEqual(list(steps), [])

    def test_reject_invalid_input(self):
        for dataset, params in [([[1], [2]], {}), ([[0, 1], [1, 3]], {"epochs": 0}),
                                ([[0, 1], [1, 3]], {"learning_rate": float("nan")})]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                list(self.runner.steps(dataset, params))

    def test_logistic_probabilities_loss_and_threshold(self):
        dataset = [[-2, -1, 0], [0, -1, 0], [-1, 2, 1], [2, 1, 1]]
        x, y = np.array(dataset)[:, :2], np.array(dataset)[:, 2]
        rows = list(self.runner.steps(dataset, {"mode": "logistic"}))
        last_loss = float("inf")
        for predicted, metrics in rows:
            p = np.frombuffer(predicted.payload, dtype="<f4")
            w1, w2, bias, loss, threshold = np.frombuffer(metrics.payload, dtype="<f4")
            expected = 1 / (1 + np.exp(-(x @ [w1, w2] + bias)))
            np.testing.assert_allclose(p, expected, atol=1e-6)
            self.assertAlmostEqual(loss, -np.log(np.where(y, expected, 1 - expected)).mean(), places=6)
            self.assertLessEqual(loss, last_loss)
            last_loss = loss
        self.assertEqual(threshold, 0.5)
        np.testing.assert_array_equal(p >= threshold, y)
        changed = list(self.runner.steps(dataset, {"mode": "logistic", "threshold": 0.95}))[-1]
        self.assertEqual(changed[0].payload, rows[-1][0].payload)
        moved_threshold = np.frombuffer(changed[1].payload, dtype="<f4")[-1]
        self.assertTrue(np.any((p >= moved_threshold) != (p >= threshold)))

    def test_logistic_validates_classes_and_threshold(self):
        for dataset, threshold in [([[0, 0, 0], [1, 1, 2]], 0.5),
                                   ([[0, 0, 1], [1, 1, 1]], 0.5),
                                   ([[0, 0, 0], [1, 1, 1]], 1)]:
            with self.subTest(dataset=dataset, threshold=threshold), self.assertRaises(ValueError):
                list(self.runner.steps(dataset, {"mode": "logistic", "threshold": threshold}))

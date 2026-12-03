import unittest
from threading import Event

import numpy as np

from app.runners import load_runner


class SVMTests(unittest.TestCase):
    def setUp(self):
        self.stop = Event()
        self.runner = load_runner("svm")(self.stop)

    def field(self, data, params):
        (tensors,) = list(self.runner.steps(data, params))
        grid, bounds, mask, scores, applied = tensors
        self.assertEqual([t.tensor_id for t in tensors], [1, 2, 3, 4, 5])
        xmin, xmax, ymin, ymax = np.frombuffer(bounds.payload, "<f4")
        rows, cols = grid.shape
        xx, yy = np.meshgrid(np.linspace(float(xmin), float(xmax), cols), np.linspace(float(ymin), float(ymax), rows))
        return (xx, yy, np.frombuffer(grid.payload, "<f4").reshape(rows, cols),
                np.frombuffer(mask.payload, "u1"), np.frombuffer(scores.payload, "<f4"),
                np.frombuffer(applied.payload, "<f4"))

    def test_linear_boundary_margins_and_support_indices(self):
        xx, _, field, mask, scores, _ = self.field(
            [[-2, 0, 0], [-1, 0, 0], [1, 0, 1], [2, 0, 1]], {"kernel": "linear"})
        np.testing.assert_allclose(field, xx, atol=1e-6)
        np.testing.assert_array_equal(mask, [0, 1, 1, 0])
        np.testing.assert_allclose(scores, [-2, -1, 1, 2])

    def test_rbf_matches_analytical_two_point_solution(self):
        for gamma in (0.2, 3):
            with self.subTest(gamma=gamma):
                xx, yy, field, mask, scores, params = self.field(
                    [[-1, 0, 0], [1, 0, 1]], {"kernel": "rbf", "gamma": gamma, "C": 5})
                alpha = 1 / (1 - np.exp(-4 * gamma))
                expected = alpha * (np.exp(-gamma * ((xx - 1)**2 + yy**2))
                                    - np.exp(-gamma * ((xx + 1)**2 + yy**2)))
                np.testing.assert_allclose(field, expected, atol=2e-6)
                np.testing.assert_allclose(scores, [-1, 1], atol=2e-6)
                np.testing.assert_array_equal(mask, [1, 1])
                np.testing.assert_allclose(params, [5, gamma])

    def test_rbf_limit_and_cancellation(self):
        points = [[-1, 0, 0], [1, 0, 1]] * 1500
        self.assertEqual(len(list(self.runner.steps(points, {"kernel": "rbf"}))), 1)
        with self.assertRaisesRegex(ValueError, "3000"):
            list(self.runner.steps(points + [points[0]], {"kernel": "rbf"}))
        self.stop.set()
        self.assertEqual(list(self.runner.steps(points[:2], {})), [])

    def test_invalid_inputs(self):
        for points, params in [([[0, 0, 1], [1, 1, 1]], {}), ([[0, 0, 0], [1, 1, 2]], {}),
                               ([[0, 0, 0], [1, 1, 1]], {"gamma": 0})]:
            with self.subTest(points=points, params=params), self.assertRaises(ValueError):
                list(self.runner.steps(points, params))

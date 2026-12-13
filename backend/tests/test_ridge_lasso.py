import json
import unittest
from pathlib import Path
from threading import Event

import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, Ridge

from app.protocol import DType
from app.runners import load_runner


FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/ridge-lasso.json"
PRESETS = json.loads(FIXTURE.read_text(encoding="utf-8"))
SQUARE = PRESETS["square"]


class RidgeLassoTests(unittest.TestCase):
    def setUp(self):
        self.stop = Event()
        self.runner = load_runner("ridge-lasso")(self.stop)

    def fit(self, rows, mode, alpha):
        (frame,) = self.runner.steps(rows, {"mode": mode, "alpha": alpha})
        self.assertEqual([(t.tensor_id, t.dtype, t.shape) for t in frame],
                         [(1, DType.F32, (2,)), (2, DType.F32, (2,)),
                          (3, DType.F32, (3,)), (4, DType.F32, (len(rows),))])
        return [np.frombuffer(t.payload, dtype="<f4") for t in frame]

    def test_fits_match_sklearn_with_and_without_penalties(self):
        # Include a shifted, correlated design with a negative slope and nonzero intercept.
        shifted = [[1, 3, 9], [2, 2, 6], [3, 5, 9], [5, 9, 8], [8, 7, 1], [9, 10, 4]]
        for rows in (*PRESETS.values(), shifted):
            x1, x2, y = np.array(rows, dtype=np.float64).T
            x = np.column_stack((x1, x2))
            ols = LinearRegression().fit(x, y)
            for mode in ("ridge", "lasso"):
                for step in range(81):
                    alpha = step / 20
                    with self.subTest(mode=mode, alpha=alpha, rows=rows):
                        if alpha == 0:
                            reference = ols
                        elif mode == "ridge":
                            reference = Ridge(alpha=alpha).fit(x, y)
                        else:
                            reference = Lasso(alpha=alpha, tol=1e-13, max_iter=10000).fit(x, y)
                        w, baseline, metrics, predictions = self.fit(rows, mode, alpha)
                        expected = reference.predict(x)
                        np.testing.assert_allclose(w, reference.coef_, atol=1e-6)
                        np.testing.assert_allclose(baseline, ols.coef_, atol=1e-6)
                        expected_mse = np.mean((expected - y) ** 2)
                        np.testing.assert_allclose(metrics, [reference.intercept_, expected_mse, alpha], atol=1e-6)
                        np.testing.assert_allclose(predictions, expected, atol=1e-6)
                        if mode == "lasso":
                            np.testing.assert_array_equal(w == 0, reference.coef_ == 0)

    def test_lasso_threshold_and_ridge_at_same_alpha(self):
        for mode, alpha, expected in [
            ("ridge", 1, [1.6, 0.2]), ("lasso", 1, [1, 0]),
            ("lasso", 0.2, [1.8, 0.05]), ("lasso", 0.25, [1.75, 0]), ("lasso", 2, [0, 0]),
        ]:
            with self.subTest(mode=mode, alpha=alpha):
                weights, _, _, _ = self.fit(SQUARE, mode, alpha)
                np.testing.assert_allclose(weights, expected, atol=0)

    def test_constant_columns_and_unpenalized_intercept(self):
        for mode in ("ridge", "lasso"):
            w, _, metrics, predictions = self.fit([[5, 1, 4], [5, 1, 6]], mode, 4)
            np.testing.assert_array_equal(w, [0, 0])
            np.testing.assert_array_equal(metrics, [5, 1, 4])
            np.testing.assert_array_equal(predictions, [5, 5])
            w, _, _, _ = self.fit([[0.1, 0.2, y] for y in (1, 2, 4)], mode, 0)
            np.testing.assert_array_equal(w, [0, 0])

    def test_correlated_features_drop_the_first_weight_and_keep_the_intercept(self):
        rows = PRESETS["correlated"]
        for alpha, expected in [(0.45, [0.075, -1.0875]), (0.5, [0, -1]), (1.5, [0, 0])]:
            with self.subTest(alpha=alpha):
                w, baseline, metrics, predictions = self.fit(rows, "lasso", alpha)
                np.testing.assert_allclose(w, expected, atol=0)
                np.testing.assert_allclose(baseline, [0.75, -1.875])
                self.assertEqual(metrics[0], 3)
                if alpha == 0.5:
                    np.testing.assert_array_equal(predictions, [4, 2, 4, 2])
                    ridge = self.fit(rows, "ridge", alpha)[0]
                    self.assertTrue(np.all(ridge != 0))

    def test_rejects_invalid_datasets_and_parameters(self):
        for rows in ([], SQUARE[:1], SQUARE * 1251, [[1, 2], [2, 3]], [[1, 2, np.inf], [0, 1, 2]],
                     [[1e40, 2, 0], [1, 0, 2]], [[1, 2, -1e30], [1, 2, 1e30]]):
            with self.subTest(size=len(rows)), self.assertRaises(ValueError):
                list(self.runner.steps(rows, {}))
        for params in ({"alpha": -1}, {"alpha": 4.1}, {"alpha": np.nan}, {"alpha": True},
                       {"mode": "elastic"}, {"beta": 1}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                list(self.runner.steps(SQUARE, params))

    def test_point_limit_and_cancellation(self):
        predictions = self.fit(SQUARE * 1250, "lasso", 1)[-1]
        self.assertEqual(len(predictions), 5000)
        self.stop.set()
        self.assertEqual(list(self.runner.steps(SQUARE, {})), [])

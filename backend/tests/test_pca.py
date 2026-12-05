import json
import unittest
from pathlib import Path
from threading import Event

import numpy as np
from sklearn.decomposition import PCA

from app.protocol import DType
from app.runners import load_runner


FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures"
SAMPLE = json.loads((FIXTURES / "pca-3d.json").read_text())
VOLUME = json.loads((FIXTURES / "pca-volume.json").read_text())
Runner = load_runner(SAMPLE["algo_id"])


class PcaTests(unittest.TestCase):
    def result(self, dataset):
        frame, = Runner(Event()).steps(dataset, SAMPLE["params"])
        shapes = [(3,), (3, 3), (3,), (3,), (len(dataset), 3)]
        self.assertEqual([(t.tensor_id, t.dtype, t.shape) for t in frame],
                         [(i, DType.F32, shape) for i, shape in enumerate(shapes, 1)])
        return [np.frombuffer(t.payload, "<f4").reshape(t.shape) for t in frame]

    def test_sample_and_asymmetric_cloud_match_sklearn_up_to_axis_sign(self):
        rng = np.random.default_rng(42)
        asymmetric = rng.normal(size=(37, 3)) @ [[2, 1, 0], [0, 1, 3], [1, 0, 1]] + [8, -4, 2]
        for dataset in [SAMPLE["dataset"], VOLUME["dataset"], asymmetric.tolist()]:
            with self.subTest(n=len(dataset)):
                mean, axes, variance, ratios, scores = self.result(dataset)
                model = PCA(svd_solver="full").fit(dataset)
                # An axis reversal must reverse the entire corresponding score column.
                signs = np.sign(np.sum(axes * model.components_, axis=1))
                np.testing.assert_allclose(mean, model.mean_, atol=1e-6)
                np.testing.assert_allclose(axes, model.components_ * signs[:, None], atol=1e-6)
                np.testing.assert_allclose(variance, model.explained_variance_, rtol=1e-6)
                np.testing.assert_allclose(ratios, model.explained_variance_ratio_, atol=1e-6)
                np.testing.assert_allclose(scores, model.transform(dataset) * signs, atol=2e-6)
                np.testing.assert_allclose(scores @ axes + mean, dataset, atol=2e-6)

    def test_preset_has_one_dominant_axis(self):
        mean, axes, variance, ratios, _ = self.result(SAMPLE["dataset"])
        np.testing.assert_array_equal(mean, [4, -2, 3])
        self.assertAlmostEqual(abs(axes[0] @ (np.array([2, 2, 1]) / 3)), 1, places=6)
        np.testing.assert_allclose(variance, np.array([2160, 72, 18]) / 7, rtol=1e-6)
        np.testing.assert_allclose(ratios, [0.96, 0.032, 0.008], atol=1e-7)

    def test_ratios_are_scale_free_for_tiny_coordinates(self):
        points = np.array(SAMPLE["dataset"]) * 1e-180
        _, _, _, ratios, _ = self.result(points.tolist())
        np.testing.assert_allclose(ratios, [0.96, 0.032, 0.008], atol=1e-7)

    def test_lesson_presets_keep_different_fractions_in_the_same_plane(self):
        mean, axes, _, ratios, _ = self.result(SAMPLE["dataset"])
        other_mean, other_axes, _, other_ratios, scores = self.result(VOLUME["dataset"])
        np.testing.assert_array_equal(other_mean, mean)
        np.testing.assert_allclose(np.abs(axes @ other_axes.T), np.eye(3), atol=1e-6)
        np.testing.assert_allclose(other_ratios, [0.512, 0.288, 0.2], atol=1e-7)
        self.assertAlmostEqual(float(sum(ratios[:2])), 0.992, places=6)
        self.assertAlmostEqual(float(sum(other_ratios[:2])), 0.80, places=6)
        np.testing.assert_allclose(np.abs(scores[:, 2]), 15, atol=1e-6)

    def test_two_points_and_constant_cloud(self):
        data = [[-1, -2, 3], [3, 2, 3]]
        mean, axes, variance, ratios, scores = self.result(data)
        np.testing.assert_allclose(variance, [16, 0, 0], atol=1e-7)
        np.testing.assert_allclose(ratios, [1, 0, 0], atol=1e-7)
        np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(scores @ axes + mean, data, atol=1e-6)
        mean, axes, variance, ratios, scores = self.result([[0.1, 4, -2]] * 10)
        np.testing.assert_allclose(mean, [0.1, 4, -2])
        np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-6)
        for values in (variance, ratios, scores):
            np.testing.assert_array_equal(values, np.zeros_like(values))

    def test_invalid_data_and_cancellation(self):
        for dataset in ([], [[1, 2, 3]], [[0, 0], [1, 2]], [[0, 0, 0], [1, 2, np.nan]],
                        [[0, 0, 0], [1e25, 2, 3]], [[0, 0, 0]] * 5001):
            with self.subTest(n=len(dataset)), self.assertRaises(ValueError):
                list(Runner(Event()).steps(dataset, {}))
        stopped = Event()
        stopped.set()
        self.assertEqual(list(Runner(stopped).steps(SAMPLE["dataset"], {})), [])

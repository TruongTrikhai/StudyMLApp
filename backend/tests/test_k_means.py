import json
import unittest
from pathlib import Path
from threading import Event

import numpy as np
from sklearn.cluster import KMeans

from app.protocol import DType
from app.runners import load_runner


FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures"
SAMPLE = json.loads((FIXTURES / "k-means-2d.json").read_text())
DATA, PARAMS = SAMPLE["dataset"], SAMPLE["params"]
Runner = load_runner(SAMPLE["algo_id"])


def unpack(tensors):
    return [np.frombuffer(t.payload, "<f4").reshape(t.shape) for t in tensors]


class KMeansTests(unittest.TestCase):
    def setUp(self):
        self.stop = Event()
        self.runner = Runner(self.stop, seed=SAMPLE["seed"])

    def test_assignments_means_and_sse_by_hand(self):
        frames = list(self.runner.steps(DATA, PARAMS))
        expected = [
            ([[0, -1], [3, 0]], [0, 0, 1, 1, 1, 1], 210),
            ([[0, 0], [9, 0]], [0, 0, 0, 1, 1, 1], 37),
            ([[1, 0], [11, 0]], [0, 0, 0, 1, 1, 1], 22),
        ]
        self.assertEqual(len(frames), len(expected))
        for tensors, (centers, labels, sse) in zip(frames, expected):
            self.assertEqual([(t.tensor_id, t.dtype, t.shape) for t in tensors],
                             [(1, DType.F32, (2, 2)), (2, DType.F32, (6,)), (3, DType.F32, (1,))])
            for values, reference in zip(unpack(tensors), [centers, labels, [sse]]):
                np.testing.assert_array_equal(values, reference)

    def test_seed_limit_and_final_snapshot(self):
        frames = list(self.runner.frame_steps(1, DATA, PARAMS))
        self.assertEqual(frames, list(self.runner.frame_steps(1, DATA, PARAMS)))
        self.assertNotEqual(frames[0], next(Runner(Event(), seed=0).frame_steps(1, DATA, PARAMS)))
        self.assertEqual(frames[-1:], list(self.runner.frame_steps(1, DATA, PARAMS, final_only=True)))
        self.assertEqual(frames[:2], list(self.runner.frame_steps(1, DATA, {**PARAMS, "max_iter": 1})))

    def test_trace_preserves_the_assignments_used_to_update_each_center(self):
        frames = list(self.runner.steps(DATA, {**PARAMS, "trace": "assignments"}))
        self.assertEqual(len(frames[0]), 3)
        for before, after in zip(frames, frames[1:]):
            *_, trace = after
            self.assertEqual((trace.tensor_id, trace.dtype, trace.shape), (4, DType.F32, (6,)))
            self.assertEqual(trace.payload, before[1].payload)
            centers, _, _, labels = unpack(after)
            for group, center in enumerate(centers):
                np.testing.assert_allclose(np.mean(np.asarray(DATA)[labels == group], axis=0), center)

    def test_drawing_point_limit(self):
        data = [[0, 0]] * 5000
        self.assertEqual(next(self.runner.steps(data, {"k": 1}))[1].shape, (5000,))
        with self.assertRaises(ValueError):
            next(self.runner.steps(data + [[1, 0]], {"k": 1}))

    def test_final_frame_matches_sklearn_across_distance_batches(self):
        points = np.random.default_rng(77).normal(size=(293, 2))
        frames = list(self.runner.steps(points.tolist(), {"k": 4}))
        initial, _, _ = unpack(frames[0])
        reference = KMeans(n_clusters=4, init=initial, n_init=1, algorithm="lloyd", tol=0).fit(points)
        centers, labels, sse = unpack(frames[-1])
        np.testing.assert_allclose(centers, reference.cluster_centers_, rtol=1e-6)
        np.testing.assert_array_equal(labels, reference.labels_)
        np.testing.assert_allclose(sse, [reference.inertia_], rtol=1e-6)

    def test_empty_cluster_and_ties_keep_stable_ids(self):
        frames = list(self.runner.steps([[4, 3], [4, 3]], {"k": 2}))
        for frame in frames:
            centers, labels, sse = unpack(frame)
            np.testing.assert_array_equal(centers, [[4, 3], [4, 3]])
            np.testing.assert_array_equal(labels, [0, 0])
            np.testing.assert_array_equal(sse, [0])

    def test_one_cluster_moves_to_the_mean_with_total_squared_distance_172(self):
        initial, final = self.runner.steps(DATA, {"k": 1})
        for tensors in (initial, final):
            centers, labels, sse = unpack(tensors)
            self.assertTrue(np.isfinite(centers).all())
            np.testing.assert_array_equal(labels, np.zeros(len(DATA)))
            np.testing.assert_allclose(sse, [np.square(DATA - centers[0]).sum()])
        centers, _, sse = unpack(final)
        np.testing.assert_array_equal(centers, [[6, 0]])
        np.testing.assert_array_equal(sse, [172])

    def test_cluster_becomes_empty_then_keeps_its_previous_center(self):
        sample = json.loads((FIXTURES / "k-means-empty.json").read_text())
        points = np.asarray(sample["dataset"])
        runner = Runner(Event(), seed=sample["seed"])
        initial, reassigned, final = [unpack(tensors) for tensors in runner.steps(points.tolist(), sample["params"])]
        for centers, labels, sse in (initial, reassigned, final):
            self.assertTrue(np.isfinite(centers).all())
            selected = centers[labels.astype(int)]
            np.testing.assert_allclose(sse, [np.square(points - selected).sum()], rtol=1e-6)
        np.testing.assert_array_equal(initial[1], [0, 2, 0, 0, 1, 2])
        np.testing.assert_array_equal(reassigned[1], [1, 1, 0, 0, 1, 0])
        np.testing.assert_array_equal(reassigned[0][2], [4, 2])
        np.testing.assert_array_equal(final[0][2], reassigned[0][2])
        np.testing.assert_array_equal(final[1], reassigned[1])
        np.testing.assert_allclose(final[0], [[10/3, 14/3], [7/3, 1/3], [4, 2]])
        np.testing.assert_allclose(final[2], [26/3])

    def test_cancellation_and_invalid_inputs(self):
        steps = self.runner.steps(DATA, PARAMS)
        next(steps)
        self.stop.set()
        self.assertEqual(list(steps), [])
        self.stop.clear()
        for data, params in [
            ([], {"k": 1}), ([[1, 2, 3]], {"k": 1}), (DATA, {"k": 7}),
            (DATA, {"k": 0}), (DATA, {"max_iter": 0}), ([[float("nan"), 1]], {"k": 1}),
            ([[1e99, 0]], {"k": 1}), ([[1e30, 0], [-1e30, 0]], {"k": 1}),
        ]:
            with self.subTest(params=params, data=data), self.assertRaises(ValueError):
                list(self.runner.steps(data, params))

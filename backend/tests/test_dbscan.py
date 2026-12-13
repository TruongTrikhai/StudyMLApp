import json
import unittest
from pathlib import Path
from threading import Event

import numpy as np
from sklearn.cluster import DBSCAN

from app.protocol import DType
from app.runners import load_runner


SAMPLES = json.loads((Path(__file__).resolve().parents[2] / "tests/fixtures/dbscan.json").read_text())
GROUPS = SAMPLES["groups"]
CHAIN = SAMPLES["chain"]


def unpack(frame):
    return [np.frombuffer(t.payload, dtype="<f4" if t.dtype == DType.F32 else "u1") for t in frame]


class DbscanTests(unittest.TestCase):
    def setUp(self):
        self.stop = Event()
        self.runner = load_runner("dbscan")(self.stop)

    def check_reference(self, data, eps, minimum):
        ref = DBSCAN(eps=eps, min_samples=minimum, algorithm="kd_tree").fit(data)
        (frame,) = self.runner.steps(data, {"eps": eps, "min_samples": minimum})
        labels, roles, counts, state, neighbors, changes = unpack(frame)
        expected_roles = np.where(ref.labels_ < 0, 3, 2)
        expected_roles[ref.core_sample_indices_] = 1
        np.testing.assert_array_equal(labels, ref.labels_)
        np.testing.assert_array_equal(roles, expected_roles)
        np.testing.assert_array_equal(np.flatnonzero(labels == -1), np.flatnonzero(ref.labels_ == -1))
        np.testing.assert_array_equal(state[:3], [eps, minimum, 3])
        distances = np.linalg.norm(np.array(data)[:, None] - np.array(data)[None, :], axis=2)
        np.testing.assert_array_equal(counts, (distances <= eps).sum(axis=1))
        np.testing.assert_array_equal(neighbors, np.flatnonzero(distances[int(state[3])] <= eps))
        self.assertFalse(changes.any())

    def test_every_slider_combination_matches_sklearn(self):
        for name, data in SAMPLES.items():
            for quarter in range(1, 11):
                for minimum in range(1, 9):
                    with self.subTest(preset=name, eps=quarter / 4, minimum=minimum):
                        self.check_reference(data, quarter / 4, minimum)

    def test_trace_includes_the_center_and_radius_boundary_and_expands_only_core_points(self):
        steps = list(self.runner.steps(GROUPS, {"trace": "expansion"}))
        frame = steps[0]
        self.assertEqual([t.tensor_id for t in frame], [1, 2, 3, 4, 5, 6])
        self.assertEqual([t.shape for t in frame], [(12,), (12,), (12,), (4,), (5,), (12,)])
        labels, roles, counts, state, neighbors, changes = unpack(frame)
        np.testing.assert_array_equal(state, [1, 4, 1, 0])
        np.testing.assert_array_equal(neighbors, [0, 1, 2, 3, 4])
        self.assertEqual(counts[0], 5)
        np.testing.assert_array_equal(labels[:6], [0, 0, 0, 0, 0, -2])
        np.testing.assert_array_equal(roles[:6], [1, 1, 2, 2, 2, 0])
        np.testing.assert_array_equal(np.flatnonzero(changes), neighbors)
        self.assertEqual([tuple(unpack(s)[3][2:]) for s in steps], [(1, 0), (2, 1), (1, 7), (0, 11), (3, 0)])
        np.testing.assert_array_equal(np.flatnonzero(unpack(steps[1])[5]), [5, 6])
        final_labels, final_roles, counts, *_ = unpack(steps[-1])
        np.testing.assert_array_equal(final_labels, [0] * 7 + [1] * 4 + [-1])
        np.testing.assert_array_equal(final_roles, [1, 1, 2, 2, 2, 2, 2, 1, 2, 2, 2, 3])
        self.assertEqual(counts[-1], 1)
        self.assertEqual(steps[-1], next(self.runner.steps(GROUPS, {})))
        self.assertEqual(list(self.runner.frame_steps(5, GROUPS, {"trace": "expansion"}, final_only=True)),
                         list(self.runner.frame_steps(5, GROUPS, {"trace": "expansion"}))[-1:])

    def test_noise_becomes_border_and_a_border_does_not_extend_the_chain(self):
        steps = [unpack(step) for step in self.runner.steps(CHAIN, {"trace": "expansion"})]
        self.assertEqual((steps[0][0][0], steps[0][1][0]), (-1, 3))
        self.assertEqual((steps[1][0][0], steps[1][1][0], steps[1][5][0]), (0, 2, 2))
        np.testing.assert_array_equal(steps[-1][0], [0, 0, 0, 0, 0, -1, -1, -1])
        extended = next(self.runner.steps(CHAIN, {"min_samples": 3}))
        np.testing.assert_array_equal(unpack(extended)[0], np.zeros(len(CHAIN)))

    def test_duplicates_shared_border_and_isolated_points(self):
        # The middle point touches both components but has too few neighbors to join them.
        shared = [[0, 0], [-1, 0], [-1.5, 0], [-1.5, 0], [1, 0], [1.5, 0], [1.5, 0]]
        for data in (shared, shared[::-1]):
            self.check_reference(data, 1, 4)
        self.check_reference([[1, 1]], 1, 1)
        self.check_reference([[1, 1]], 1, 2)
        self.check_reference([[0, 0], [0, 0], [5, 0]], 0.5, 2)

    def test_input_limits_and_cancellation(self):
        for data in ([], [[1]], [[1, 2, 3]], [[1, np.nan]], [[np.inf, 1]], [[1e39, 2]], [[1, 2]] * 5001):
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                list(self.runner.steps(data, {}))
        for params in ({"eps": 0}, {"eps": -1}, {"eps": np.nan}, {"min_samples": 0},
                       {"min_samples": 1.2}, {"min_samples": True}, {"trace": 1}, {"other": 1}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                list(self.runner.steps(GROUPS, params))
        steps = self.runner.steps(GROUPS, {"trace": "expansion"})
        next(steps)
        self.stop.set()
        self.assertEqual(list(steps), [])
        self.assertEqual(list(self.runner.steps(GROUPS, {})), [])

    def test_dense_limit_in_one_result(self):
        (result,) = self.runner.steps([[0, 0]] * 5000, {"min_samples": 5000})
        labels, roles, counts, *_ = unpack(result)
        self.assertTrue(np.all(labels == 0) and np.all(roles == 1) and np.all(counts == 5000))

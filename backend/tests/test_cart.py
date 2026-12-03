import json
import unittest
from pathlib import Path
from threading import Event

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from app.protocol import DType
from app.runners import load_runner


FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures"
SAMPLE = json.loads((FIXTURES / "cart-2d.json").read_text(encoding="utf-8"))


class CARTTests(unittest.TestCase):
    def setUp(self):
        self.stop = Event()
        self.runner = load_runner(SAMPLE["algo_id"])(self.stop)

    def read_tree(self, data, params):
        (tensors,) = self.runner.steps(data, params)
        nodes, thresholds = tensors
        self.assertEqual((nodes.tensor_id, nodes.dtype, nodes.shape[1]), (1, DType.F32, 5))
        self.assertEqual((thresholds.tensor_id, thresholds.dtype, thresholds.shape), (2, DType.U8, (nodes.shape[0], 8)))
        return np.frombuffer(nodes.payload, "<f4").reshape(nodes.shape), np.frombuffer(thresholds.payload, "<f8")

    def check_paths(self, data, params, queries):
        nodes, thresholds = self.read_tree(data, params)
        features = np.asarray([row[:2] for row in data], dtype=np.float32)
        labels = [row[2] for row in data]
        reference = DecisionTreeClassifier(criterion="gini", random_state=0, **params).fit(features, labels)
        np.testing.assert_array_equal(nodes[:, 4], reference.tree_.n_node_samples)
        np.testing.assert_array_equal(thresholds, reference.tree_.threshold)
        queries = np.asarray(queries, dtype=np.float32)
        paths = reference.decision_path(queries)
        leaves = reference.apply(queries)
        predictions = reference.predict(queries)
        for i, point in enumerate(queries):
            path = []
            node = 0
            while True:
                self.assertTrue(0 <= node < len(nodes) and node not in path)
                path.append(node)
                feature, left, right, label, _ = map(int, nodes[node])
                if left == -1:
                    self.assertEqual(right, -1)
                    break
                self.assertIn(feature, (0, 1))
                node = left if point[feature] <= thresholds[node] else right
            np.testing.assert_array_equal(path, paths.getrow(i).indices)
            self.assertEqual((node, label), (leaves[i], predictions[i]))
        return nodes

    def test_sample_paths_and_points_on_both_split_planes(self):
        data = SAMPLE["dataset"]
        queries = [row[:2] for row in data] + [[0, 2], [3, 1]]
        nodes = self.check_paths(data, SAMPLE["params"], queries)
        self.assertEqual(len(nodes), 5)
        self.assertEqual(int(nodes[4, 3]), 2)

    def test_adjacent_float32_points_remain_separable(self):
        low = np.nextafter(np.float32(16), np.float32(np.inf))
        high = np.nextafter(low, np.float32(np.inf))
        # Rounding the true split to float32 would make it equal to high.
        self.assertEqual(np.float32((float(low) + float(high)) / 2), high)
        data = [[float(low), 0, -5], [float(high), 0, 10]]
        nodes = self.check_paths(data, {}, [row[:2] for row in data])
        self.assertEqual(len(nodes), 3)

    def test_single_leaf_and_depth_limit(self):
        nodes = self.check_paths([[4, 2, 7]], {}, [[4, 2], [0, 0]])
        self.assertEqual(nodes.tolist(), [[-2, -1, -1, 7, 1]])
        data = SAMPLE["dataset"]
        nodes = self.check_paths(data, {"max_depth": 1}, [row[:2] for row in data])
        self.assertEqual(len(nodes), 3)

    def test_studio_acceptance_datasets_against_sklearn(self):
        examples = json.loads((FIXTURES / "cart-acceptance.json").read_text(encoding="utf-8"))
        for name, expected_leaves in [("multiSplit", 4), ("singleClass", 1)]:
            with self.subTest(preset=name):
                example = examples[name]
                data = example["dataset"]
                # Probe each cut at equality and either side, as well as points outside the training grid.
                probes = [[x, y] for x in (-5, 0, 0.01, 2, 2.01, 5) for y in (-5, 0, 0.01, 5)]
                nodes = self.check_paths(data, example["params"], [row[:2] for row in data] + probes)
                leaves = nodes[nodes[:, 1] == -1]
                self.assertEqual(len(leaves), expected_leaves)
                self.assertEqual(int(leaves[:, 4].sum()), len(data))
                self.assertEqual(set(leaves[:, 3]), {row[2] for row in data})

    def test_invalid_data_and_params(self):
        for data, params in [
            ([], {}), ([[0, 0, 1]] * 5001, {}), ([[1, 0]], {}), ([[1, 3, 0.5]], {}),
            ([[float("nan"), 0, 1]], {}), ([[1e50, 0, 1]], {}), ([[0, 0, 2**24 + 1]], {}),
            (SAMPLE["dataset"], {"max_depth": 0}), (SAMPLE["dataset"], {"unknown": 1}),
        ]:
            with self.subTest(size=len(data), params=params), self.assertRaises(ValueError):
                list(self.runner.steps(data, params))

    def test_cancelled_run_emits_no_frame(self):
        self.stop.set()
        self.assertEqual(list(self.runner.frames(1, SAMPLE["dataset"], {})), [])

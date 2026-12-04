"""Проверки KNN на известных ответах, независимом эталоне и зафиксированных группах."""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import unittest

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.utils.validation import NotFittedError

from ml_2026.data import DATA_DIR, load_datasets, load_split
from ml_2026.knn import KNNClassifier, KNNRegressor
from ml_2026.preprocessing import MissingnessFilter, physical_size


class TestKNN(unittest.TestCase):
    def test_distance_changes_neighbor(self):
        X = [[0, 3], [2, 2]]
        self.assertEqual(KNNClassifier(1, p=1, backend="scipy").fit(X, [0, 1]).predict([[0, 0]])[0], 0)
        self.assertEqual(KNNClassifier(1, p=2, backend="scipy").fit(X, [0, 1]).predict([[0, 0]])[0], 1)

    def test_zero_distance_and_tied_vote(self):
        X = [[0, 0], [0, 0], [2, 2]]
        classifier = KNNClassifier(3, weights="distance", backend="scipy").fit(X, [0, 1, 1])
        np.testing.assert_allclose(classifier.predict_proba([[0, 0]]), [[0.5, 0.5]])
        self.assertEqual(classifier.predict([[0, 0]])[0], 0)
        regressor = KNNRegressor(3, weights="distance", backend="scipy").fit(X, [2, 6, 100])
        np.testing.assert_allclose(regressor.predict([[0, 0]]), [4])

    def compare_with_sklearn(self, backend):
        X = np.sin(np.arange(90).reshape(30, 3) * 0.37)
        query = np.cos(np.arange(21).reshape(7, 3) * 0.21)
        labels = (X[:, 0] + X[:, 1] ** 2 > 0.3).astype(int)
        values = 2 * X[:, 0] - X[:, 1] + X[:, 2] ** 2
        for p in (1, 2):
            for weights in ("uniform", "distance"):
                params = dict(n_neighbors=5, weights=weights, p=p)
                with self.subTest(backend=backend, p=p, weights=weights):
                    own = KNNClassifier(**params, backend=backend, batch_size=3).fit(X, labels)
                    reference = KNeighborsClassifier(**params).fit(X, labels)
                    np.testing.assert_allclose(own.predict_proba(query), reference.predict_proba(query), atol=2e-6)
                    own_reg = KNNRegressor(**params, backend=backend, batch_size=3).fit(X, values)
                    reference_reg = KNeighborsRegressor(**params).fit(X, values)
                    np.testing.assert_allclose(own_reg.predict(query), reference_reg.predict(query), atol=2e-6)
                    if backend == "mps":
                        self.assertTrue(all(device.startswith("mps") for device in own.last_devices_.values()))
                        self.assertTrue(all(device.startswith("mps") for device in own_reg.last_devices_.values()))

    def test_cpu_reference(self):
        self.compare_with_sklearn("scipy")

    @unittest.skipUnless(torch.backends.mps.is_available(), "Требуется доступ к Metal")
    def test_metal_reference(self):
        self.compare_with_sklearn("mps")

    @unittest.skipUnless(torch.backends.mps.is_available(), "Требуется доступ к Metal")
    def test_metal_probabilities_stay_in_unit_interval(self):
        X = np.arange(128, dtype=float).reshape(-1, 1) * 0.031
        y = (np.arange(128) >= 64).astype(int)
        query = np.arange(100, dtype=float).reshape(-1, 1) * 0.036 + 0.01364
        model = KNNClassifier(9, weights="distance", p=1, batch_size=64).fit(X, y)
        probabilities = model.predict_proba(query)
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=2e-7, rtol=0)

    def test_invalid_inputs(self):
        with self.assertRaises(NotFittedError):
            KNNRegressor(backend="scipy").predict([[1]])
        with self.assertRaises(ValueError):
            KNNRegressor(3, backend="scipy").fit([[1], [2]], [1, 2])
        with self.assertRaises(ValueError):
            KNNRegressor(1, backend="scipy").fit([[np.nan]], [1])

    def test_no_automatic_fallback(self):
        from unittest.mock import patch
        with patch("torch.backends.mps.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "переход на CPU запрещён"):
                KNNRegressor(1).fit([[1]], [1])

    def test_preprocessing_uses_train_only(self):
        train = pd.DataFrame({"a": [1, np.nan, 3], "b": [np.nan, np.nan, 4]})
        valid = pd.DataFrame({"a": [np.nan], "b": [5]})
        selector = MissingnessFilter().fit(train)
        self.assertEqual(selector.transform(valid).columns.tolist(), ["a"])
        sizes = physical_size(pd.DataFrame({"SIZE": [1, 5, 6, 7]}))
        np.testing.assert_array_equal(sizes["CONTAINER_CM"], [7, 20, 0, 0])
        np.testing.assert_array_equal(sizes["GAS_OPENING"], [0, 0, 0.5, 1])

    def test_saved_partitions(self):
        acoustic, household = load_datasets()
        for name, frame in (("acoustic", acoustic), ("household", household)):
            train, test, cv = load_split(name, len(frame))
            self.assertFalse(set(train) & set(test))
            self.assertEqual(sorted(np.r_[train, test]), list(range(len(frame))))
            all_validation = []
            groups = pd.read_csv(DATA_DIR / "splits/acoustic.csv")["group_id"].to_numpy() if name == "acoustic" else None
            if groups is not None:
                self.assertFalse(set(groups[train]) & set(groups[test]))
            for inner_train, inner_valid in cv:
                self.assertFalse(set(inner_train) & set(inner_valid))
                if name == "acoustic":
                    self.assertEqual(len(inner_train) + len(inner_valid), len(train))
                else:
                    self.assertLess(inner_train.max(), inner_valid.min() - 1)
                all_validation.extend(inner_valid)
                if groups is not None:
                    self.assertFalse(set(groups[train[inner_train]]) & set(groups[train[inner_valid]]))
            if name == "acoustic":
                self.assertEqual(sorted(all_validation), list(range(len(train))))
            else:
                self.assertEqual(len(set(all_validation)), len(all_validation))


if __name__ == "__main__":
    unittest.main()

"""Проверки порогов CART, критериев, остановки и независимого эталона."""

import unittest

import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.validation import NotFittedError

from ml_2026.trees import CARTClassifier, CARTRegressor


class TestCART(unittest.TestCase):
    def test_known_split(self):
        X = np.arange(8).reshape(-1, 1)
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        tree = CARTClassifier(max_depth=1).fit(X, y)
        self.assertEqual(tree.tree_.threshold, 3.5)
        np.testing.assert_array_equal(tree.predict(X), y)
        self.assertEqual(tree.n_leaves_, 2)

    def test_regression_leaf_means(self):
        X = np.arange(4).reshape(-1, 1)
        tree = CARTRegressor(max_depth=1).fit(X, [1, 3, 10, 12])
        np.testing.assert_allclose(tree.predict(X), [2, 2, 11, 11])
        self.assertEqual(tree.tree_.threshold, 1.5)

    def test_constant_features(self):
        X = np.ones((4, 2))
        classifier = CARTClassifier().fit(X, ["a", "a", "a", "b"])
        np.testing.assert_allclose(classifier.predict_proba([[1, 1]]), [[0.75, 0.25]])
        regressor = CARTRegressor().fit(X, [1, 2, 3, 4])
        np.testing.assert_allclose(regressor.predict([[1, 1]]), [2.5])
        self.assertEqual(regressor.node_count_, 1)

    def test_min_samples_and_depth(self):
        X = np.arange(60).reshape(30, 2)
        y = np.sin(np.arange(30))
        tree = CARTRegressor(max_depth=3, min_samples_leaf=4).fit(X, y)
        self.assertLessEqual(tree.depth_, 3)
        stack = [tree.tree_]
        while stack:
            node = stack.pop()
            if node.feature == -1:
                self.assertGreaterEqual(node.n_samples, 4)
            else:
                stack += [node.left, node.right]

    def test_multiclass(self):
        X = np.arange(9).reshape(-1, 1)
        y = np.repeat(["a", "b", "c"], 3)
        tree = CARTClassifier().fit(X, y)
        np.testing.assert_array_equal(tree.predict(X), y)
        np.testing.assert_allclose(tree.predict_proba(X).sum(axis=1), 1)

    def test_xor_requires_zero_gain_first_split(self):
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([0, 1, 1, 0])
        for estimator in (CARTClassifier, CARTRegressor):
            tree = estimator(max_depth=2).fit(X, y)
            np.testing.assert_allclose(tree.predict(X), y)
            self.assertEqual(tree.depth_, 2)
            self.assertEqual(tree.n_leaves_, 4)
            np.testing.assert_allclose(tree.feature_importances_.sum(), 1)

    def test_against_sklearn_on_distinct_thresholds(self):
        X = np.arange(30, dtype=float).reshape(-1, 1)
        targets = [((X[:, 0] > 9) & (X[:, 0] < 23)).astype(int), np.sin(X[:, 0] / 5)]
        for own_class, library_class, y in (
            (CARTClassifier, DecisionTreeClassifier, targets[0]),
            (CARTRegressor, DecisionTreeRegressor, targets[1]),
        ):
            own = own_class(max_depth=3, min_samples_leaf=2).fit(X, y)
            library = library_class(max_depth=3, min_samples_leaf=2, random_state=643009859).fit(X, y)
            np.testing.assert_allclose(own.predict(X + 0.1), library.predict(X + 0.1))
            np.testing.assert_allclose(own.feature_importances_.sum(), 1)

    def test_large_offset_and_small_target_scale(self):
        X = np.arange(8).reshape(-1, 1)
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
        for shift, scale in ((1e10, 1), (0, 1e-10)):
            tree = CARTRegressor(max_depth=1).fit(X, shift + scale * y)
            np.testing.assert_allclose(tree.predict(X), shift + scale * y, rtol=0, atol=1e-14)
            self.assertEqual(tree.tree_.threshold, 3.5)

    def test_validation(self):
        with self.assertRaises(NotFittedError):
            CARTRegressor().predict([[0]])
        with self.assertRaises(ValueError):
            CARTRegressor(max_depth=0).fit([[0], [1]], [0, 1])
        with self.assertRaises(ValueError):
            CARTRegressor().fit([[np.nan]], [0])


if __name__ == "__main__":
    unittest.main()

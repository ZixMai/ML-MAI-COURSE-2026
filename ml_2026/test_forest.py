"""Проверки bootstrap, агрегации, меток классов и воспроизводимости леса."""

import unittest

import numpy as np

from ml_2026.forest import RandomForestClassifier, RandomForestRegressor
from ml_2026.trees import CARTRegressor


class TestForest(unittest.TestCase):
    def setUp(self):
        self.X = np.sin(np.arange(120).reshape(40, 3) / 7)
        self.y = self.X[:, 0] + self.X[:, 1] ** 2
        self.labels = np.where(self.y > 0.3, "positive", "negative")
        self.seed = 643009859

    def test_single_tree_without_bootstrap(self):
        forest = RandomForestRegressor(
            n_estimators=1, bootstrap=False, max_features=None, max_depth=3,
            min_samples_leaf=2, random_state=self.seed,
        ).fit(self.X, self.y)
        tree = CARTRegressor(max_depth=3, min_samples_leaf=2).fit(self.X, self.y)
        np.testing.assert_allclose(forest.predict(self.X), tree.predict(self.X))

    def test_regression_aggregation(self):
        forest = RandomForestRegressor(n_estimators=7, random_state=self.seed).fit(self.X, self.y)
        expected = np.mean([tree.predict(self.X) for tree in forest.estimators_], axis=0)
        np.testing.assert_allclose(forest.predict(self.X), expected)

    def test_bootstrap(self):
        forest = RandomForestRegressor(n_estimators=7, random_state=self.seed).fit(self.X, self.y)
        for sample in forest.estimators_samples_:
            self.assertEqual(len(sample), len(self.X))
            self.assertLess(len(np.unique(sample)), len(sample))
            self.assertTrue(np.all((sample >= 0) & (sample < len(self.X))))
        self.assertFalse(np.array_equal(forest.estimators_samples_[0], forest.estimators_samples_[1]))

    def test_reproducibility_including_parallel_fit(self):
        params = dict(n_estimators=7, random_state=self.seed)
        first = RandomForestClassifier(**params, n_jobs=1).fit(self.X, self.labels)
        second = RandomForestClassifier(**params, n_jobs=2).fit(self.X, self.labels)
        np.testing.assert_allclose(first.predict_proba(self.X), second.predict_proba(self.X), atol=0)
        for one, two in zip(first.estimators_samples_, second.estimators_samples_):
            np.testing.assert_array_equal(one, two)

    def test_missing_class_in_bootstrap(self):
        X = np.array([[0], [1], [2]])
        y = np.array(["a", "a", "b"])
        forest = RandomForestClassifier(
            n_estimators=20, min_samples_leaf=1, random_state=self.seed,
        ).fit(X, y)
        self.assertTrue(any(len(tree.classes_) == 1 for tree in forest.estimators_))
        probabilities = forest.predict_proba(X)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        expected = np.zeros_like(probabilities)
        for tree in forest.estimators_:
            for column, label in enumerate(tree.classes_):
                expected[:, np.flatnonzero(forest.classes_ == label)[0]] += tree.predict_proba(X)[:, column]
        np.testing.assert_allclose(probabilities, expected / 20)

    def test_importances_and_depth(self):
        forest = RandomForestRegressor(
            n_estimators=7, max_depth=3, random_state=self.seed,
        ).fit(self.X, self.y)
        self.assertTrue(all(tree.depth_ <= 3 for tree in forest.estimators_))
        np.testing.assert_allclose(forest.feature_importances_.sum(), 1)
        self.assertTrue(np.all(forest.feature_importances_ >= 0))

    def test_invalid_forest(self):
        with self.assertRaises(ValueError):
            RandomForestRegressor(n_estimators=0).fit(self.X, self.y)


if __name__ == "__main__":
    unittest.main()

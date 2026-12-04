"""Проверки шага бустинга, функции потерь и вероятностей на известных задачах."""

import unittest

import numpy as np
from scipy.special import expit
from sklearn.base import clone
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.utils.validation import NotFittedError

from ml_2026.boosting import GradientBoostingClassifier, GradientBoostingRegressor
from ml_2026.trees import CARTRegressor


class TestBoosting(unittest.TestCase):
    def test_one_regression_step(self):
        X = np.array([[0], [1], [2], [3]], dtype=float)
        model = GradientBoostingRegressor(
            n_estimators=1, learning_rate=0.5, max_depth=1, min_samples_leaf=1,
        ).fit(X, [0, 0, 4, 4])
        np.testing.assert_allclose(model.predict(X), [1, 1, 3, 3])
        np.testing.assert_allclose(model.train_loss_, [4, 1])
        self.assertIsInstance(model.estimators_[0], CARTRegressor)

    def test_one_logistic_step(self):
        X = np.array([[0], [1], [2], [3]], dtype=float)
        model = GradientBoostingClassifier(
            n_estimators=1, learning_rate=0.2, max_depth=1, min_samples_leaf=1,
        ).fit(X, ["no", "no", "yes", "yes"])
        np.testing.assert_allclose(model.decision_function(X), [-0.1, -0.1, 0.1, 0.1])
        np.testing.assert_allclose(model.predict_proba(X)[:, 1], expit([-0.1, -0.1, 0.1, 0.1]))
        self.assertLess(model.train_loss_[-1], model.train_loss_[0])

    def test_constant_target_and_constant_features(self):
        X = np.zeros((12, 2))
        regressor = GradientBoostingRegressor(n_estimators=5).fit(X, np.full(12, 3.25))
        np.testing.assert_allclose(regressor.predict(X), 3.25)
        np.testing.assert_allclose(regressor.train_loss_, 0)
        classifier = GradientBoostingClassifier(n_estimators=5).fit(X, [0] * 8 + [1] * 4)
        np.testing.assert_allclose(classifier.predict_proba(X), np.tile([2 / 3, 1 / 3], (12, 1)))

    def test_losses_and_simple_generalization(self):
        X = np.linspace(-1, 1, 160).reshape(-1, 1)
        train = np.arange(0, len(X), 2)
        valid = np.arange(1, len(X), 2)
        y = X[:, 0] ** 2 + 2 * X[:, 0]
        regressor = GradientBoostingRegressor(
            n_estimators=50, learning_rate=0.2, max_depth=2, min_samples_leaf=2,
        ).fit(X[train], y[train])
        self.assertTrue(np.all(np.diff(regressor.train_loss_) <= 1e-12))
        self.assertLess(mean_squared_error(y[valid], regressor.predict(X[valid])), 0.01)
        classifier = GradientBoostingClassifier(
            n_estimators=40, learning_rate=0.2, max_depth=2, min_samples_leaf=2,
        ).fit(X[train], (X[train, 0] > 0).astype(int))
        self.assertTrue(np.all(np.diff(classifier.train_loss_) <= 1e-12))
        self.assertGreater(accuracy_score(X[valid, 0] > 0, classifier.predict(X[valid])), 0.95)
        probability = classifier.predict_proba(X[valid])
        self.assertTrue(np.isfinite(probability).all())
        np.testing.assert_allclose(probability.sum(axis=1), 1)
        self.assertTrue(((0 <= probability) & (probability <= 1)).all())

    def test_repeated_fit_and_clone(self):
        X = np.arange(12, dtype=float).reshape(-1, 1)
        y = np.sin(X[:, 0])
        model = GradientBoostingRegressor(n_estimators=7, min_samples_leaf=1, random_state=643009859)
        model.fit(X, y)
        first = model.predict(X)
        model.fit(X, y)
        self.assertEqual(len(model.estimators_), 7)
        np.testing.assert_allclose(first, model.predict(X))
        self.assertEqual(clone(model).get_params(), model.get_params())

    def test_interaction_with_zero_initial_split_gain(self):
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y = np.array([0, 1, 1, 0])
        classifier = GradientBoostingClassifier(
            n_estimators=5, max_depth=2, min_samples_leaf=1,
        ).fit(X, y)
        np.testing.assert_array_equal(classifier.predict(X), y)
        regressor = GradientBoostingRegressor(
            n_estimators=1, learning_rate=1, max_depth=2, min_samples_leaf=1,
        ).fit(X, y)
        np.testing.assert_allclose(regressor.predict(X), y)

    def test_invalid_inputs(self):
        with self.assertRaises(NotFittedError):
            GradientBoostingRegressor().predict([[0]])
        with self.assertRaises(NotFittedError):
            GradientBoostingClassifier().predict([[0]])
        with self.assertRaises(ValueError):
            GradientBoostingRegressor(n_estimators=0).fit([[0], [1]], [0, 1])
        with self.assertRaises(ValueError):
            GradientBoostingClassifier().fit([[0], [1], [2]], [0, 1, 2])
        with self.assertRaises(ValueError):
            GradientBoostingRegressor(learning_rate=0).fit([[0], [1]], [0, 1])


if __name__ == "__main__":
    unittest.main()

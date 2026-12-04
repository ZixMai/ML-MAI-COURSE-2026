"""Проверки целевых функций, устойчивости и соответствия независимому эталону."""

import unittest

import numpy as np
from scipy.optimize import check_grad
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.utils.validation import NotFittedError
from threadpoolctl import threadpool_limits

from ml_2026.linear import LinearRegressor, LogisticClassifier, logistic_loss_gradient


class TestLinearModels(unittest.TestCase):
    def test_logistic_gradient(self):
        X = np.array([[1, 0.5], [-2, 1], [0.2, -1.5], [2, 3]], dtype=float)
        y = np.array([0, 1, 1, 0])
        parameters = np.array([0.3, -0.5, 0.7])
        error = check_grad(
            lambda v: logistic_loss_gradient(v, X, y, 0.2)[0],
            lambda v: logistic_loss_gradient(v, X, y, 0.2)[1],
            parameters,
        )
        self.assertLess(error, 1e-6)

    def test_stable_extreme_logits(self):
        loss, gradient = logistic_loss_gradient(
            np.array([1000.0, 0.0]), np.array([[1.0], [-1.0]]), np.array([0, 1]), 0
        )
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(np.isfinite(gradient).all())
        self.assertAlmostEqual(loss, 1000)
        self.assertAlmostEqual(gradient[0], 1)

    def test_logistic_matches_sklearn(self):
        X = np.sin(np.arange(180).reshape(60, 3) * 0.37)
        y = np.where(X[:, 0] + X[:, 1] ** 2 > 0.3, "yes", "no")
        query = np.cos(np.arange(30).reshape(10, 3) * 0.21)
        for C in (0.1, 1, 10):
            with self.subTest(C=C), threadpool_limits(limits=1):
                own = LogisticClassifier(C=C, tol=1e-10).fit(X, y)
                reference = LogisticRegression(C=C, tol=1e-10, max_iter=3000).fit(X, y)
                np.testing.assert_array_equal(own.classes_, reference.classes_)
                np.testing.assert_allclose(own.predict_proba(query), reference.predict_proba(query), atol=2e-6)
                np.testing.assert_array_equal(own.predict(query), reference.predict(query))

    def test_known_linear_solution(self):
        X = np.array([[0, 0], [1, 0], [0, 1], [2, 1]], dtype=float)
        y = X @ np.array([2, -1]) + 3
        model = LinearRegressor().fit(X, y)
        np.testing.assert_allclose(model.coef_, [2, -1], atol=1e-12)
        self.assertAlmostEqual(model.intercept_, 3)
        np.testing.assert_allclose(model.predict([[3, 2]]), [7], atol=1e-12)

    def test_singular_linear_system(self):
        X = np.column_stack([np.arange(12), 2 * np.arange(12), np.ones(12)])
        y = 3 * np.arange(12) + 1
        own = LinearRegressor().fit(X, y)
        reference = LinearRegression().fit(X, y)
        self.assertTrue(np.isfinite(own.coef_).all())
        np.testing.assert_allclose(own.predict(X), reference.predict(X), atol=1e-10)

    def test_ridge_matches_sklearn(self):
        X = np.sin(np.arange(120).reshape(40, 3) * 0.27)
        y = 2 * X[:, 0] - X[:, 1] + X[:, 2] ** 2 + 0.7
        for alpha in (0.1, 10, 100):
            for fit_intercept in (True, False):
                with self.subTest(alpha=alpha, intercept=fit_intercept):
                    own = LinearRegressor(alpha=alpha, fit_intercept=fit_intercept).fit(X, y)
                    reference = Ridge(alpha=alpha, fit_intercept=fit_intercept, solver="svd").fit(X, y)
                    np.testing.assert_allclose(own.predict(X), reference.predict(X), atol=1e-10)

    def test_invalid_inputs(self):
        with self.assertRaises(NotFittedError):
            LinearRegressor().predict([[0]])
        with self.assertRaises(ValueError):
            LinearRegressor(alpha=-1).fit([[0], [1]], [0, 1])
        with self.assertRaises(ValueError):
            LogisticClassifier(C=0).fit([[0], [1]], [0, 1])
        with self.assertRaises(ValueError):
            LogisticClassifier().fit([[0], [1], [2]], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()

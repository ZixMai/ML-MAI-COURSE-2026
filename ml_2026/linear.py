"""Логистическая и линейная регрессии с явно заданными целевыми функциями."""

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def logistic_loss_gradient(parameters, X, y, l2):
    """Средняя log-loss + l2/2 * ||w||²; свободный член не штрафуется."""
    weights, intercept = parameters[:-1], parameters[-1]
    logits = X @ weights + intercept
    residuals = expit(logits) - y
    loss = np.mean(np.logaddexp(0, logits) - y * logits)
    loss += 0.5 * l2 * np.dot(weights, weights)
    gradient = np.r_[X.T @ residuals / len(y) + l2 * weights, residuals.mean()]
    return float(loss), gradient


class LogisticClassifier(ClassifierMixin, BaseEstimator):
    """Бинарная логистическая регрессия; SciPy используется только как оптимизатор."""

    def __init__(self, C=1.0, tol=1e-8, max_iter=3000):
        self.C = C
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        classes, encoded = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Эта реализация предназначена для бинарной классификации")
        if not np.isfinite(self.C) or self.C <= 0:
            raise ValueError("C должен быть положительным конечным числом")
        if self.tol <= 0 or self.max_iter < 1:
            raise ValueError("tol и max_iter должны быть положительными")

        # sklearn минимизирует сумму потерь + ||w||²/(2C).
        # Деление всей функции на n даёт эквивалентный коэффициент 1/(C*n).
        l2 = 1 / (self.C * len(X))
        result = minimize(
            logistic_loss_gradient,
            np.zeros(X.shape[1] + 1),
            args=(X, encoded, l2),
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": self.max_iter,
                "gtol": self.tol,
                "ftol": 64 * np.finfo(float).eps,
                "maxls": 50,
            },
        )
        if not result.success:
            raise RuntimeError(f"Оптимизация логистической регрессии не сошлась: {result.message}")
        self.classes_ = classes
        self.coef_ = result.x[:-1][None, :]
        self.intercept_ = np.array([result.x[-1]])
        self.n_iter_ = np.array([result.nit])
        self.loss_ = float(result.fun)
        self.gradient_norm_ = float(np.linalg.norm(result.jac, ord=np.inf))
        self.optimization_message_ = str(result.message)
        self.backend_ = "CPU"
        return self

    def decision_function(self, X):
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X):
        positive = expit(self.decision_function(X))
        return np.column_stack([1 - positive, positive])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


class LinearRegressor(RegressorMixin, BaseEstimator):
    """МНК при alpha=0 и Ridge при alpha>0, без явного обращения матрицы."""

    def __init__(self, alpha=0.0, fit_intercept=True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha должен быть неотрицательным конечным числом")
        X_offset = X.mean(axis=0) if self.fit_intercept else np.zeros(X.shape[1])
        y_offset = y.mean() if self.fit_intercept else 0.0
        centered_X, centered_y = X - X_offset, y - y_offset
        if self.alpha:
            # Ridge как обычный МНК для расширенной системы:
            # ||Xw-y||² + alpha*||w||² = ||[X;sqrt(alpha)I]w-[y;0]||².
            centered_X = np.vstack([centered_X, np.sqrt(self.alpha) * np.eye(X.shape[1])])
            centered_y = np.r_[centered_y, np.zeros(X.shape[1])]
        condition = max(centered_X.shape) * np.finfo(float).eps
        self.coef_, _, self.rank_, self.singular_ = lstsq(centered_X, centered_y, cond=condition)
        self.intercept_ = float(y_offset - X_offset @ self.coef_)
        self.backend_ = "CPU"
        return self

    def predict(self, X):
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_

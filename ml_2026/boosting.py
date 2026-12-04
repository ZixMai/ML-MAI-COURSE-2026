"""Градиентный бустинг над собственными CART-деревьями.

Вычисления явно выполняются на CPU через NumPy. Здесь реализованы начальный
прогноз, отрицательный градиент, последовательное обучение деревьев и сумма
поправок. Это обычный градиентный бустинг, а не воспроизведение алгоритмов CatBoost.
"""

from numbers import Integral

import numpy as np
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ml_2026.trees import CARTRegressor


class _GradientBoosting(BaseEstimator):
    def __init__(
        self,
        n_estimators=60,
        learning_rate=0.1,
        max_depth=2,
        min_samples_leaf=5,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def _fit_ensemble(self, X, y, classification):
        if not isinstance(self.n_estimators, Integral) or self.n_estimators < 1:
            raise ValueError("n_estimators должен быть положительным целым")
        if not np.isfinite(self.learning_rate) or not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate должен принадлежать (0, 1]")
        if classification:
            self.initial_prediction_ = float(logit(y.mean()))
        else:
            self.initial_prediction_ = float(y.mean())
        prediction = np.full(len(y), self.initial_prediction_, dtype=float)
        self.estimators_ = []
        self.train_loss_ = [self._loss(y, prediction, classification)]
        rng = np.random.default_rng(self.random_state)

        for _ in range(self.n_estimators):
            residual = y - expit(prediction) if classification else y - prediction
            tree = CARTRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(np.iinfo(np.int32).max)),
            )
            tree.fit(X, residual)
            prediction += self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
            self.train_loss_.append(self._loss(y, prediction, classification))

        self.train_loss_ = np.asarray(self.train_loss_)
        return self

    @staticmethod
    def _loss(y, prediction, classification):
        if classification:
            return float(np.mean(np.logaddexp(0, prediction) - y * prediction))
        return float(np.mean((y - prediction) ** 2))

    def _raw_predict(self, X):
        check_is_fitted(self, "estimators_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        prediction = np.full(len(X), self.initial_prediction_, dtype=float)
        for tree in self.estimators_:
            prediction += self.learning_rate * tree.predict(X)
        return prediction


class GradientBoostingRegressor(RegressorMixin, _GradientBoosting):
    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        return self._fit_ensemble(X, y.astype(float), classification=False)

    def predict(self, X):
        return self._raw_predict(X)


class GradientBoostingClassifier(ClassifierMixin, _GradientBoosting):
    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("Эта реализация рассчитана на бинарную классификацию")
        return self._fit_ensemble(X, encoded.astype(float), classification=True)

    def decision_function(self, X):
        return self._raw_predict(X)

    def predict_proba(self, X):
        probability = expit(self.decision_function(X))
        return np.column_stack((1 - probability, probability))

    def predict(self, X):
        check_is_fitted(self, "classes_")
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

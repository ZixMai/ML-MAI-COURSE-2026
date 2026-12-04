"""Случайный лес из собственных CART: bootstrap и случайные признаки в узлах."""

from numbers import Integral

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ml_2026.trees import CARTClassifier, CARTRegressor


class _Forest(BaseEstimator):
    def __init__(
        self, n_estimators=40, max_depth=8, min_samples_split=2,
        min_samples_leaf=2, max_features="sqrt", bootstrap=True,
        random_state=None, n_jobs=1,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _fit_forest(self, X, y, tree_class):
        if not isinstance(self.n_estimators, Integral) or self.n_estimators < 1:
            raise ValueError("n_estimators должен быть положительным целым числом")
        if not isinstance(self.bootstrap, bool):
            raise ValueError("bootstrap должен быть bool")
        rng = np.random.default_rng(self.random_state)
        self.estimators_samples_ = [
            rng.integers(0, len(X), len(X)) if self.bootstrap else np.arange(len(X))
            for _ in range(self.n_estimators)
        ]
        seeds = rng.integers(0, np.iinfo(np.uint32).max, self.n_estimators)

        def fit_one(sample, seed):
            tree = tree_class(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(seed),
            )
            return tree.fit(X[sample], y[sample])

        self.estimators_ = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(fit_one)(sample, seed)
            for sample, seed in zip(self.estimators_samples_, seeds)
        )
        self.feature_importances_ = np.mean(
            [tree.feature_importances_ for tree in self.estimators_], axis=0
        )
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self


class RandomForestClassifier(ClassifierMixin, _Forest):
    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_ = np.unique(y)
        return self._fit_forest(X, y, CARTClassifier)

    def predict_proba(self, X):
        check_is_fitted(self, "estimators_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        result = np.zeros((len(X), len(self.classes_)))
        for tree in self.estimators_:
            columns = np.searchsorted(self.classes_, tree.classes_)
            result[:, columns] += tree.predict_proba(X)
        return result / len(self.estimators_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class RandomForestRegressor(RegressorMixin, _Forest):
    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        return self._fit_forest(X, y.astype(float), CARTRegressor)

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        result = np.zeros(len(X))
        for tree in self.estimators_:
            result += tree.predict(X)
        return result / len(self.estimators_)

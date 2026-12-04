"""CART с самостоятельным поиском порогов: Gini для классов, MSE для регрессии."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


@dataclass
class _Node:
    value: np.ndarray | float
    n_samples: int
    impurity: float
    feature: int = -1
    threshold: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None


class _CART(BaseEstimator):
    def __init__(
        self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
        max_features=None, random_state=None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _validate_parameters(self):
        if self.max_depth is not None and (
            not isinstance(self.max_depth, Integral) or self.max_depth < 1
        ):
            raise ValueError("max_depth должен быть положительным целым числом или None")
        for name, lower in (("min_samples_split", 2), ("min_samples_leaf", 1)):
            value = getattr(self, name)
            if not isinstance(value, Integral) or value < lower:
                raise ValueError(f"{name} должен быть целым числом не меньше {lower}")
        n_features = self.n_features_in_
        if self.max_features is None:
            self.max_features_ = n_features
        elif self.max_features == "sqrt":
            self.max_features_ = max(1, int(np.sqrt(n_features)))
        elif self.max_features == "log2":
            self.max_features_ = max(1, int(np.log2(n_features)))
        elif isinstance(self.max_features, Integral) and 1 <= self.max_features <= n_features:
            self.max_features_ = int(self.max_features)
        elif isinstance(self.max_features, Real) and 0 < self.max_features <= 1:
            self.max_features_ = max(1, int(self.max_features * n_features))
        else:
            raise ValueError("Недопустимое значение max_features")

    def _fit_tree(self, X, y):
        self._validate_parameters()
        self.rng_ = np.random.default_rng(self.random_state)
        self.feature_importances_ = np.zeros(self.n_features_in_)
        self.depth_ = 0
        self.n_leaves_ = 0
        self.node_count_ = 0
        self.tree_ = self._build(X, y, depth=0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def _find_split(self, X, y):
        n = len(y)
        features = np.arange(self.n_features_in_)
        if self.max_features_ < len(features):
            features = self.rng_.choice(features, self.max_features_, replace=False)
        best_gain = -np.inf
        best_split = None
        if self._classification:
            encoded = np.eye(len(self.classes_))[y]
            totals = encoded.sum(axis=0)
            parent_score = np.square(totals).sum() / n
        else:
            centered = y - y.mean()
            parent_score = centered.sum() ** 2 / n

        for feature in features:
            order = np.argsort(X[:, feature], kind="stable")
            values = X[order, feature]
            positions = np.flatnonzero(values[:-1] < values[1:])
            positions = positions[
                (positions + 1 >= self.min_samples_leaf)
                & (n - positions - 1 >= self.min_samples_leaf)
            ]
            if not len(positions):
                continue
            left_n = positions + 1
            right_n = n - left_n
            if self._classification:
                left = np.cumsum(encoded[order], axis=0)[positions]
                right = totals - left
                score = np.square(left).sum(axis=1) / left_n + np.square(right).sum(axis=1) / right_n
            else:
                cumulative = np.cumsum(centered[order])
                left = cumulative[positions]
                right = cumulative[-1] - left
                score = np.square(left) / left_n + np.square(right) / right_n
            index = int(np.argmax(score))
            gain = float(score[index] - parent_score)
            tolerance = 32 * np.finfo(float).eps * max(abs(score[index]), abs(parent_score), np.finfo(float).tiny)
            if gain >= -tolerance and gain > best_gain:
                position = positions[index]
                lower, upper = values[position], values[position + 1]
                threshold = lower / 2 + upper / 2
                if not lower <= threshold < upper:
                    threshold = lower
                best_gain = max(0.0, gain)
                best_split = (int(feature), float(threshold), best_gain)
        return best_split

    def _build(self, X, y, depth):
        self.node_count_ += 1
        self.depth_ = max(self.depth_, depth)
        if self._classification:
            value = np.bincount(y, minlength=len(self.classes_)) / len(y)
            impurity = float(1 - np.square(value).sum())
        else:
            value = float(y.mean())
            impurity = float(np.mean(np.square(y - value)))
        node = _Node(value=value, n_samples=len(y), impurity=impurity)
        stop = (
            len(y) < max(self.min_samples_split, 2 * self.min_samples_leaf)
            or np.all(y == y[0])
            or (self.max_depth is not None and depth >= self.max_depth)
        )
        split = None if stop else self._find_split(X, y)
        if split is None:
            self.n_leaves_ += 1
            return node
        node.feature, node.threshold, gain = split
        mask = X[:, node.feature] <= node.threshold
        self.feature_importances_[node.feature] += gain
        node.left = self._build(X[mask], y[mask], depth + 1)
        node.right = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def _predict_values(self, X):
        check_is_fitted(self, "tree_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        shape = (len(X), len(self.classes_)) if self._classification else (len(X),)
        result = np.empty(shape)
        stack = [(self.tree_, np.arange(len(X)))]
        while stack:
            node, rows = stack.pop()
            if not len(rows):
                continue
            if node.feature == -1:
                result[rows] = node.value
                continue
            mask = X[rows, node.feature] <= node.threshold
            stack.append((node.left, rows[mask]))
            stack.append((node.right, rows[~mask]))
        return result


class CARTClassifier(ClassifierMixin, _CART):
    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self._classification = True
        return self._fit_tree(X, encoded)

    def predict_proba(self, X):
        return self._predict_values(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class CARTRegressor(RegressorMixin, _CART):
    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        self._classification = False
        return self._fit_tree(X, y.astype(float))

    def predict(self, X):
        return self._predict_values(X)

"""KNN: собственные поиск соседей, веса, голосование и регрессия.

SciPy вычисляет только расстояния в явном CPU-режиме. В режиме MPS
расстояния, поиск соседей и агрегация выполняются тензорными операциями
PyTorch на GPU; готовые модели или поиск соседей sklearn не используются.
"""

import os
from numbers import Integral

import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def require_mps():
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Перед импортом torch установите PYTORCH_ENABLE_MPS_FALLBACK=0")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Metal недоступен. Автоматический переход на CPU запрещён.")
    return torch.device("mps")


class _KNN(BaseEstimator):
    def __init__(self, n_neighbors=5, weights="uniform", p=2, backend="mps", batch_size=128):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p
        self.backend = backend
        self.batch_size = batch_size

    def _fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        if not isinstance(self.n_neighbors, Integral) or not 1 <= self.n_neighbors <= len(X):
            raise ValueError("Число соседей должно быть от 1 до размера train")
        if self.weights not in ("uniform", "distance") or self.p not in (1, 2):
            raise ValueError("Поддерживаются веса uniform/distance и расстояния p=1/2")
        if not isinstance(self.batch_size, Integral) or self.batch_size < 1:
            raise ValueError("batch_size должен быть положительным целым числом")
        if self.backend not in ("mps", "scipy"):
            raise ValueError("Укажите backend='mps' или явный CPU-режим 'scipy'")
        self.X_ = X.copy()
        if self.backend == "mps":
            self.device_ = require_mps()
            self.X_device_ = torch.as_tensor(X, dtype=torch.float32, device=self.device_)
        return y

    def _neighbors_numpy(self, X):
        distances = cdist(X, self.X_, metric="cityblock" if self.p == 1 else "euclidean")
        indices = np.argpartition(distances, self.n_neighbors - 1, axis=1)[:, :self.n_neighbors]
        selected = np.take_along_axis(distances, indices, axis=1)
        order = np.argsort(selected, axis=1, kind="stable")
        return np.take_along_axis(selected, order, axis=1), np.take_along_axis(indices, order, axis=1)

    def _neighbors_mps(self, X):
        query = torch.as_tensor(X, dtype=torch.float32, device=self.device_)
        difference = (query[:, None, :] - self.X_device_[None, :, :]).abs()
        distances = difference.sum(-1) if self.p == 1 else difference.square().sum(-1).sqrt()
        selected, indices = torch.topk(distances, self.n_neighbors, dim=1, largest=False, sorted=True)
        self.last_devices_ = {"distances": str(distances.device), "neighbors": str(indices.device)}
        return selected, indices

    def _weights_numpy(self, distances):
        if self.weights == "uniform":
            return np.ones_like(distances)
        zero = distances == 0
        inverse = 1 / np.where(zero, 1, distances)
        return np.where(zero.any(axis=1, keepdims=True), zero, inverse)

    def _weights_mps(self, distances):
        if self.weights == "uniform":
            return torch.ones_like(distances)
        zero = distances == 0
        inverse = torch.where(zero, torch.ones_like(distances), distances).reciprocal()
        return torch.where(zero.any(dim=1, keepdim=True), zero.to(torch.float32), inverse)

    def _predict_values(self, X, classification):
        check_is_fitted(self, "y_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        parts = []
        for start in range(0, len(X), self.batch_size):
            batch = X[start:start + self.batch_size]
            if self.backend == "mps":
                with torch.inference_mode():
                    distances, neighbors = self._neighbors_mps(batch)
                    weights = self._weights_mps(distances)
                    targets = self.y_device_[neighbors]
                    if classification:
                        classes = torch.arange(len(self.classes_), device=self.device_)
                        votes = (targets[:, :, None] == classes).to(torch.float32)
                        totals = (votes * weights[:, :, None]).sum(1)
                        values = totals / totals.sum(1, keepdim=True)
                    else:
                        values = (targets * weights).sum(1) / weights.sum(1)
                    self.last_devices_["aggregation"] = str(values.device)
                    if values.device.type != "mps":
                        raise RuntimeError("Агрегация KNN покинула GPU")
                    parts.append(values.cpu().numpy())
            else:
                distances, neighbors = self._neighbors_numpy(batch)
                weights = self._weights_numpy(distances)
                targets = self.y_[neighbors]
                if classification:
                    votes = targets[:, :, None] == np.arange(len(self.classes_))
                    totals = (votes * weights[:, :, None]).sum(1)
                    values = totals / totals.sum(1, keepdims=True)
                else:
                    values = (targets * weights).sum(1) / weights.sum(1)
                parts.append(values)
                self.last_devices_ = {"distances": "cpu", "neighbors": "cpu", "aggregation": "cpu"}
        return np.concatenate(parts)


class KNNClassifier(ClassifierMixin, _KNN):
    def fit(self, X, y):
        y = self._fit(X, y)
        check_classification_targets(y)
        self.classes_, self.y_ = np.unique(y, return_inverse=True)
        if self.backend == "mps":
            self.y_device_ = torch.as_tensor(self.y_, device=self.device_)
        return self

    def predict_proba(self, X):
        return self._predict_values(X, classification=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class KNNRegressor(RegressorMixin, _KNN):
    def fit(self, X, y):
        self.y_ = self._fit(X, y).astype(float)
        if self.backend == "mps":
            self.y_device_ = torch.as_tensor(self.y_, dtype=torch.float32, device=self.device_)
        return self

    def predict(self, X):
        return self._predict_values(X, classification=False)

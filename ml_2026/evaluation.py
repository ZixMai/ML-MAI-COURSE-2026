"""Одинаковый подсчёт метрик и времени для библиотечных и собственных моделей."""

from time import perf_counter

import pandas as pd
import torch
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error


def metrics(y, prediction, task, probability=None):
    if task == "classification":
        return {
            "accuracy": accuracy_score(y, prediction),
            "balanced_accuracy": balanced_accuracy_score(y, prediction),
            "f1": f1_score(y, prediction),
            "roc_auc": roc_auc_score(y, probability),
        }
    return {
        "mae": mean_absolute_error(y, prediction),
        "rmse": root_mean_squared_error(y, prediction),
        "r2": r2_score(y, prediction),
    }


def evaluate(model, X_train, y_train, X_valid, y_valid, task):
    fitted = clone(model)
    estimator = fitted.named_steps["model"] if hasattr(fitted, "named_steps") else fitted
    on_mps = getattr(estimator, "backend", None) == "mps"
    start = perf_counter()
    fitted.fit(X_train, y_train)
    if on_mps:
        torch.mps.synchronize()
    fit_seconds = perf_counter() - start
    start = perf_counter()
    if task == "classification":
        probabilities = fitted.predict_proba(X_valid)
        prediction = fitted.classes_[probabilities.argmax(axis=1)]
        probability = probabilities[:, list(fitted.classes_).index(1)]
    else:
        prediction = fitted.predict(X_valid)
        probability = None
    if on_mps:
        torch.mps.synchronize()
    predict_seconds = perf_counter() - start
    result = metrics(y_valid, prediction, task, probability)
    result.update(fit_seconds=fit_seconds, predict_seconds=predict_seconds)
    return result, fitted, prediction, probability


def evaluate_cv(model, X, y, cv, task, name):
    rows = []
    for fold, (train, valid) in enumerate(cv, start=1):
        result, _, _, _ = evaluate(model, X.iloc[train], y.iloc[train], X.iloc[valid], y.iloc[valid], task)
        rows.append({"model": name, "fold": fold, **result})
    return pd.DataFrame(rows)


def forecast_baselines(X, y):
    """Одинаковые тестовые часы для обученных моделей и наивных прогнозов."""
    variants = {
        "Предыдущий час": "power_lag_1h",
        "Тот же час вчера": "power_lag_24h",
        "Тот же час неделю назад": "power_lag_168h",
    }
    return pd.DataFrame([
        {"model": name, **metrics(y, X[column].to_numpy(), "regression")}
        for name, column in variants.items()
    ])


def search_table(searches, task):
    rows = []
    for hypothesis, search in searches.items():
        cv = search.cv_results_
        for i, params in enumerate(cv["params"]):
            rows.append({
                "hypothesis": hypothesis,
                "k": params["model__n_neighbors"],
                "weights": params["model__weights"],
                "p": params["model__p"],
                "cv_mean": cv["mean_test_score"][i] * (-1 if task == "regression" else 1),
                "cv_std": cv["std_test_score"][i],
            })
    return pd.DataFrame(rows).sort_values("cv_mean", ascending=task == "regression", kind="stable").reset_index(drop=True)

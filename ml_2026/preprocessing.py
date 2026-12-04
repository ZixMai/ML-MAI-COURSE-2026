"""Преобразования, параметры которых обучаются только внутри train/CV."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted


def physical_size(frame):
    """В исходном SIZE смешаны диаметры ёмкостей и положения газового крана."""
    result = frame.drop(columns="SIZE").copy()
    result["CONTAINER_CM"] = frame["SIZE"].map({1: 7, 2: 12, 3: 14, 4: 16, 5: 20, 6: 0, 7: 0})
    result["GAS_OPENING"] = frame["SIZE"].map({1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0.5, 7: 1})
    return result


def classification_preprocessor(physical=False, robust=False):
    numeric = ["DISTANCE", "DESIBEL", "AIRFLOW", "FREQUENCY"]
    categorical = ["SIZE", "FUEL"]
    if physical:
        numeric += ["CONTAINER_CM", "GAS_OPENING"]
        categorical = ["FUEL"]
    columns = ColumnTransformer(
        [
            ("numeric", RobustScaler() if robust else StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("size", FunctionTransformer(physical_size) if physical else "passthrough"),
        ("columns", columns),
    ])


class MissingnessFilter(TransformerMixin, BaseEstimator):
    """Выбирает столбцы по доле пропусков в обучающей части."""

    def __init__(self, max_missing_fraction=0.5):
        self.max_missing_fraction = max_missing_fraction

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.columns_ = X.columns[X.isna().mean() <= self.max_missing_fraction].tolist()
        if not self.columns_:
            raise ValueError("Не осталось признаков после фильтрации пропусков")
        return self

    def transform(self, X):
        check_is_fitted(self, "columns_")
        return X.loc[:, self.columns_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "columns_")
        return np.asarray(self.columns_, dtype=object)


class HouseholdFeatureSelector(TransformerMixin, BaseEstimator):
    """Проверяет гипотезу о пользе дополнительных показаний приборов."""

    def __init__(self, include_meters=True):
        self.include_meters = include_meters

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.columns_ = [
            name for name in X.columns
            if self.include_meters or not name.startswith("meter_")
        ]
        return self

    def transform(self, X):
        check_is_fitted(self, "columns_")
        return X.loc[:, self.columns_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "columns_")
        return np.asarray(self.columns_, dtype=object)


def regression_preprocessor(remove_sparse=False, n_features="all", robust=False, include_meters=True):
    return Pipeline([
        ("features", HouseholdFeatureSelector(include_meters=include_meters)),
        ("missing", MissingnessFilter() if remove_sparse else "passthrough"),
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", RobustScaler() if robust else StandardScaler()),
        ("selection", SelectKBest(f_regression, k=n_features)),
    ])

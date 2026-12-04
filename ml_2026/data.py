"""Исходные данные и зафиксированные разбиения для всех лабораторных."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def make_household_frame(measurements):
    """Прогноз в начале часа: все измерительные признаки относятся к прошлому."""
    if not measurements.index.is_monotonic_increasing or not measurements.index.is_unique:
        raise ValueError("Минутные отметки должны быть уникальными и упорядоченными")
    complete = measurements.resample("h").count().eq(60).all(axis=1)
    hourly = measurements.resample("h").mean().where(complete, axis=0)
    power = hourly["Global_active_power"]
    features = pd.DataFrame(index=hourly.index)
    for lag in (1, 2, 3, 6, 24, 48, 168):
        features[f"power_lag_{lag}h"] = power.shift(lag)
    past = power.shift(1)
    for window in (3, 24, 168):
        features[f"power_mean_{window}h"] = past.rolling(window).mean()
    features["power_std_24h"] = past.rolling(24).std(ddof=0)
    for column in hourly.columns.drop("Global_active_power"):
        features[f"meter_{column.lower()}_lag_1h"] = hourly[column].shift(1)
    times = hourly.index
    periods = {
        "hour": (times.hour, 24),
        "weekday": (times.dayofweek, 7),
        "year": (times.dayofyear - 1, np.where(times.is_leap_year, 366, 365)),
    }
    for name, (value, period) in periods.items():
        angle = 2 * np.pi * value / period
        features[f"{name}_sin"] = np.sin(angle)
        features[f"{name}_cos"] = np.cos(angle)
    features["is_weekend"] = (times.dayofweek >= 5).astype(int)
    features["target_power_kw"] = power
    # Эти три лага нужны также для одинаковой оценки наивных прогнозов.
    required = ["target_power_kw", "power_lag_1h", "power_lag_24h", "power_lag_168h"]
    result = features.dropna(subset=required).rename_axis("timestamp").reset_index()
    result.attrs["complete_hours"] = int(complete.sum())
    result.attrs["incomplete_hours"] = int((~complete).sum())
    return result


def load_datasets():
    manifest = json.loads((DATA_DIR / "sources.json").read_text())
    for source in manifest["datasets"].values():
        path = DATA_DIR / source["archive"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Изменилась контрольная сумма: {path.name}")

    with zipfile.ZipFile(DATA_DIR / "raw/acoustic.zip") as archive:
        name = next(name for name in archive.namelist() if name.endswith(".xlsx"))
        acoustic = pd.read_excel(io.BytesIO(archive.read(name)))

    with zipfile.ZipFile(DATA_DIR / "raw/household.zip") as archive:
        with archive.open("household_power_consumption.txt") as source:
            raw = pd.read_csv(source, sep=";", na_values=["?", ""])
    timestamps = pd.to_datetime(raw.pop("Date") + " " + raw.pop("Time"), format="%d/%m/%Y %H:%M:%S")
    raw.index = pd.DatetimeIndex(timestamps, name="timestamp")
    household = make_household_frame(raw)

    return acoustic, household


def load_split(name, n_rows):
    """Индексы CV отсчитываются внутри train, тест не участвует в CV."""
    path = DATA_DIR / "splits" / f"{name}.csv"
    manifest = json.loads((DATA_DIR / "sources.json").read_text())
    expected = manifest["splits"][name]["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Изменилось зафиксированное разбиение: {path.name}")
    split = pd.read_csv(path)
    if not np.array_equal(split["row_id"], np.arange(n_rows)):
        raise ValueError("Разбиение не соответствует строкам исходного файла")
    train = np.flatnonzero(split["part"].eq("train"))
    test = np.flatnonzero(split["part"].eq("test"))
    folds = split.loc[train, "cv_fold"].to_numpy()
    if name == "household":
        gap = manifest["splits"][name]["cv_gap_rows"]
        cv = []
        for fold in np.unique(folds[folds > 0]):
            earlier = np.flatnonzero(folds < fold)
            cv.append((earlier[:-gap] if gap else earlier, np.flatnonzero(folds == fold)))
    else:
        cv = [
            (np.flatnonzero(folds != fold), np.flatnonzero(folds == fold))
            for fold in np.unique(folds)
        ]
    return train, test, cv

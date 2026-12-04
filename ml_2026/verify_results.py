"""Проверка сохранённых запусков, данных и метрик без повторного обучения."""

from datetime import datetime, timezone
import hashlib
import json

import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from ml_2026.data import DATA_DIR, ROOT, load_datasets, load_split
from ml_2026.preprocessing import physical_size


def regression_metrics(y, prediction):
    error = np.asarray(y) - np.asarray(prediction)
    return {
        "mae": np.abs(error).mean(),
        "rmse": np.sqrt(np.mean(error ** 2)),
        "r2": 1 - np.sum(error ** 2) / np.sum((y - np.mean(y)) ** 2),
    }


def check_notebook(path, manifest_hash):
    notebook = nbformat.read(path, as_version=4)
    run = notebook.metadata["execution_run"]
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert run["status"] == "completed", path.name
    assert run["clean_kernel"] and run["mps_fallback"] == "0", path.name
    assert run["data_manifest_sha256"] == manifest_hash, path.name
    digest = hashlib.sha256("\n\n".join(cell.source for cell in code).encode()).hexdigest()
    assert run["code_sha256"] == digest, f"Код изменён после выполнения: {path.name}"
    assert [cell.execution_count for cell in code] == list(range(1, len(code) + 1)), path.name
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            assert index and notebook.cells[index - 1].cell_type == "markdown", (path.name, index)
            assert not any(output.output_type == "error" for output in cell.outputs), (path.name, index)
    elapsed = datetime.fromisoformat(run["finished_at"]) - datetime.fromisoformat(run["started_at"])
    return {"code_cells": len(code), "clean_kernel": True, "code_hash_matches": True,
            "started_at": run["started_at"], "finished_at": run["finished_at"],
            "run_seconds": elapsed.total_seconds()}


def main():
    sources = json.loads((DATA_DIR / "sources.json").read_text())
    manifest_hash = hashlib.sha256((DATA_DIR / "sources.json").read_bytes()).hexdigest()
    acoustic, household = load_datasets()
    train_c, test_c, _ = load_split("acoustic", len(acoustic))
    train_r, test_r, cv_r = load_split("household", len(household))
    assert household.timestamp.iloc[train_r].max() < household.timestamp.iloc[test_r].min()
    for train, valid in cv_r:
        assert train.max() + 1 < valid.min()
        assert household.timestamp.iloc[train_r[train]].max() < household.timestamp.iloc[train_r[valid]].min()
    features_c = physical_size(acoustic.iloc[train_c].drop(columns="STATUS"))
    features_c = pd.get_dummies(features_c, columns=["FUEL"], dtype=int)
    features_c["STATUS"] = acoustic.iloc[train_c]["STATUS"]
    correlations = {
        "classification": features_c.corr(),
        "regression": household.iloc[train_r].drop(columns="timestamp").corr(min_periods=(len(train_r) + 1) // 2),
    }
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "data_manifest_sha256": manifest_hash,
              "household_train": len(train_r), "household_test": len(test_r),
              "temporal_cv_folds": len(cv_r), "notebooks": {}, "metric_values_checked": 0,
              "metric_tolerance_cpu": 1e-10, "metric_tolerance_mps_csv_float32": 1e-7}
    all_results = []
    for lab in range(1, 6):
        name = f"lab{lab}"
        report["notebooks"][name] = check_notebook(ROOT / f"{name}.ipynb", manifest_hash)
        directory = ROOT / "results" / name
        info = json.loads((directory / "run_info.json").read_text())
        assert info["source_sha256"] == {k: v["sha256"] for k, v in sources["datasets"].items()}
        assert info["split_sha256"] == {k: v["sha256"] for k, v in sources["splits"].items()}
        assert info["test_used_for_hyperparameter_search"] is False
        recorded = pd.read_csv(directory / "test_metrics.csv")
        expected_models = {"Dummy", "sklearn: базовый", "sklearn: улучшенный", "свой: базовый", "свой: улучшенный"}
        if lab == 5:
            expected_models.update({"CatBoost: базовый", "CatBoost: улучшенный"})
            assert info["own_improvements_from"] == "sklearn"
            assert info["sklearn_internal_early_stopping"] is False
        assert len(recorded) == 2 * len(expected_models) and set(recorded["lab"]) == {lab}
        all_results.append(recorded)
        for task, test, actual in (
            ("classification", test_c, acoustic.STATUS.iloc[test_c].to_numpy()),
            ("regression", test_r, household.target_power_kw.iloc[test_r].to_numpy()),
        ):
            predictions = pd.read_csv(directory / f"predictions_{task}.csv")
            predictions = predictions.rename(columns={
                **{column: column.replace(": p1", ": probability") for column in predictions.columns},
                "y_true": "actual",
            })
            np.testing.assert_array_equal(predictions.row_id, test)
            np.testing.assert_allclose(predictions.actual, actual, rtol=0, atol=1e-12)
            if task == "regression":
                np.testing.assert_array_equal(pd.to_datetime(predictions.timestamp), household.timestamp.iloc[test_r])
            rows = recorded[recorded.task == task]
            assert len(rows) == len(expected_models) and set(rows.model) == expected_models
            for _, row in rows.iterrows():
                values = predictions[row.model].to_numpy()
                assert np.isfinite(values).all()
                if task == "regression":
                    calculated = regression_metrics(actual, values)
                else:
                    probability = predictions[row.model + ": probability"]
                    assert probability.between(0, 1).all()
                    calculated = {"accuracy": accuracy_score(actual, values),
                                  "balanced_accuracy": balanced_accuracy_score(actual, values),
                                  "f1": f1_score(actual, values), "roc_auc": roc_auc_score(actual, probability)}
                for metric, value in calculated.items():
                    # CSV печатает float32 с соответствующим числом значащих цифр.
                    tolerance = 1e-7 if row.backend == "MPS" else 1e-10
                    np.testing.assert_allclose(row[metric], value, rtol=0, atol=tolerance)
                    report["metric_values_checked"] += 1
            cv = pd.read_csv(directory / f"cv_{task}.csv")
            assert len(cv) == 5 * len(expected_models) and set(cv.model) == expected_models
            assert cv.groupby("model").size().eq(5).all()
            stored_correlation = pd.read_csv(directory / f"correlation_{task}.csv", index_col=0)
            pd.testing.assert_frame_equal(stored_correlation, correlations[task], atol=1e-12, rtol=1e-12)
        naive = pd.read_csv(directory / "forecast_baselines.csv").set_index("model")
        for label, column in (("Предыдущий час", "power_lag_1h"), ("Тот же час вчера", "power_lag_24h"),
                              ("Тот же час неделю назад", "power_lag_168h")):
            expected = regression_metrics(household.target_power_kw.iloc[test_r].to_numpy(), household[column].iloc[test_r].to_numpy())
            for metric, value in expected.items():
                np.testing.assert_allclose(naive.loc[label, metric], value, rtol=0, atol=1e-10)
                report["metric_values_checked"] += 1
    report["notebooks"]["comparison"] = check_notebook(ROOT / "comparison.ipynb", manifest_hash)
    comparison = pd.read_csv(ROOT / "results/comparison.csv")
    pd.testing.assert_frame_equal(comparison, pd.concat(all_results, ignore_index=True), check_dtype=False)
    devices = json.loads((ROOT / "results/lab1/device_checks.json").read_text())
    assert len(devices) == 4
    assert all(value.startswith("mps") for model in devices.values() for value in model.values())
    report["mps_without_fallback"] = True
    report["main_model_results"] = int(comparison.model.ne("Dummy").sum())
    report["constant_baselines"] = int(comparison.model.eq("Dummy").sum())
    report["forecast_baselines_per_lab"] = 3
    report["source_files_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(ROOT.glob("*.py"))
    }
    report["uv_lock_sha256"] = hashlib.sha256((ROOT.parent / "uv.lock").read_bytes()).hexdigest()
    report["status"] = "passed"
    (ROOT / "results/verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Проверки доступности признаков в момент прогноза и временных границ."""

import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from ml_2026.data import load_datasets, load_split, make_household_frame
from ml_2026.preprocessing import regression_preprocessor


class TestHouseholdPreparation(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2008-01-01", periods=12 * 24 * 60, freq="min")
        values = 1 + np.sin(np.arange(len(index)) / 500)
        self.minutes = pd.DataFrame({
            "Global_active_power": values,
            "Global_reactive_power": values / 5,
            "Voltage": 230 + values,
            "Global_intensity": 5 * values,
            "Sub_metering_1": values / 3,
            "Sub_metering_2": values / 4,
            "Sub_metering_3": values / 2,
        }, index=index)

    def test_future_changes_do_not_change_forecast_features(self):
        cutoff = pd.Timestamp("2008-01-10 12:00")
        before = make_household_frame(self.minutes).set_index("timestamp")
        changed = self.minutes.copy()
        changed.loc[cutoff:] += 100
        after = make_household_frame(changed).set_index("timestamp")
        pd.testing.assert_series_equal(
            before.loc[cutoff].drop("target_power_kw"),
            after.loc[cutoff].drop("target_power_kw"),
        )
        self.assertAlmostEqual(after.loc[cutoff, "target_power_kw"] - before.loc[cutoff, "target_power_kw"], 100)

    def test_partial_hour_cannot_supply_target_or_required_history(self):
        missing_hour = pd.Timestamp("2008-01-09 12:00")
        self.minutes.loc[missing_hour + pd.Timedelta(minutes=12), "Voltage"] = np.nan
        frame = make_household_frame(self.minutes).set_index("timestamp")
        self.assertNotIn(missing_hour, frame.index)
        self.assertNotIn(missing_hour + pd.Timedelta(hours=1), frame.index)
        self.assertNotIn(missing_hour + pd.Timedelta(hours=24), frame.index)
        self.assertEqual(frame.attrs["incomplete_hours"], 1)

    def test_duplicate_timestamps_are_rejected(self):
        duplicated = pd.concat([self.minutes.iloc[:1], self.minutes])
        with self.assertRaises(ValueError):
            make_household_frame(duplicated)


class TestFixedForecastProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.household = load_datasets()
        cls.train, cls.test, cls.cv = load_split("household", len(cls.household))

    def test_holdout_and_cv_never_train_on_future(self):
        timestamps = self.household["timestamp"]
        self.assertLess(timestamps.iloc[self.train].max(), pd.Timestamp("2010-01-01"))
        self.assertGreaterEqual(timestamps.iloc[self.test].min(), pd.Timestamp("2010-01-01"))
        for (train, valid), (expected_train, expected_valid) in zip(
            self.cv, TimeSeriesSplit(n_splits=5, gap=1).split(self.train), strict=True
        ):
            np.testing.assert_array_equal(train, expected_train)
            np.testing.assert_array_equal(valid, expected_valid)
            last_label_end = timestamps.iloc[self.train[train]].max() + pd.Timedelta(hours=1)
            first_forecast = timestamps.iloc[self.train[valid]].min()
            self.assertLess(last_label_end, first_forecast)

    def test_features_are_numeric_and_naive_forecasts_are_observed(self):
        X = self.household.drop(columns=["timestamp", "target_power_kw"])
        self.assertEqual(X.shape[1], 24)
        self.assertTrue(all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes))
        self.assertFalse(X[["power_lag_1h", "power_lag_24h", "power_lag_168h"]].isna().any().any())
        before = X.iloc[self.train[:400]]
        for include_meters, width in ((True, 24), (False, 18)):
            transformed = regression_preprocessor(include_meters=include_meters).fit_transform(
                before, self.household["target_power_kw"].iloc[self.train[:400]]
            )
            self.assertEqual(transformed.shape[1], width)
            self.assertTrue(np.isfinite(transformed).all())


if __name__ == "__main__":
    unittest.main()

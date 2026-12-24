import unittest
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal
from experiment import HORIZON, backtest, evaluate_holdout, fit_forecasts, historical_radius, make_data, next_forecast


class ForecastExperimentTests(unittest.TestCase):
    def test_seed_and_daily_order(self):
        data = make_data()
        self.assertTrue(data.date.is_monotonic_increasing)
        self.assertFalse(data.date.duplicated().any())
        assert_frame_equal(data, make_data())

    def test_test_targets_never_change_forecast(self):
        data = make_data()
        _, first = evaluate_holdout(data)
        data.loc[data.index[-HORIZON:], "demand"] += 300
        _, second = evaluate_holdout(data)
        assert_frame_equal(first.drop(columns="actual"), second.drop(columns="actual"))

    def test_fixed_seasonal_baseline_and_disjoint_backtest(self):
        data = make_data()
        _, result = evaluate_holdout(data)
        baseline_week = data.demand.iloc[-HORIZON-7:-HORIZON].to_numpy()
        for block in range(0, HORIZON, 7):
            assert_allclose(result.seasonal_naive.iloc[block:block+7], baseline_week)
        periods = backtest(data)[["start", "end"]].drop_duplicates()
        self.assertEqual(len(periods), 3)
        self.assertTrue((periods.end < result.date.iloc[0]).all())
        self.assertTrue((periods.start.iloc[1:].to_numpy() > periods.end.iloc[:-1].to_numpy()).all())

    def test_radius_uses_only_three_past_windows(self):
        history = make_data().iloc[:-28]
        err = []
        for start in (len(history)-84, len(history)-56, len(history)-28):
            test = history.iloc[start:start+28]
            model = fit_forecasts(history.iloc[:start], test.date)
            err.extend(abs(test.demand.to_numpy() - model.ridge_calendar.to_numpy()))
        self.assertAlmostEqual(historical_radius(history), sorted(err)[int(np.ceil(.8*(84-1)))])

    def test_future_dates_band_and_changed_unseen_targets(self):
        data = make_data()
        start = len(data) - HORIZON
        bands, r = next_forecast(data.iloc[:start])
        assert_allclose(bands.ridge_calendar, evaluate_holdout(data)[1].ridge_calendar)
        self.assertEqual(list(bands.date), list(data.date.iloc[start:]))
        self.assertTrue(((bands.lower <= bands.ridge_calendar) &
                         (bands.ridge_calendar <= bands.upper) & (bands.lower >= 0)).all())
        self.assertTrue((bands.upper - bands.ridge_calendar - r).abs().max() < 1e-10)
        data.loc[data.index[start:], "demand"] += 500
        again, r2 = next_forecast(data.iloc[:start])
        assert_frame_equal(bands, again)
        self.assertEqual(r, r2)
        future, _ = next_forecast(data, horizon=7)
        self.assertEqual(future.date.iloc[0], data.date.iloc[-1]+pd.Timedelta(days=1))
        self.assertEqual(future.date.iloc[-1], data.date.iloc[-1]+pd.Timedelta(days=7))

    def test_calibration_rejects_bad_inputs(self):
        data = make_data()
        for kwargs in ({"coverage": 0}, {"coverage": 1}, {"coverage": np.nan},
                       {"windows": 0}, {"horizon": 0}, {"horizon": 2.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                historical_radius(data, **kwargs)
        for bad in (data.iloc[:97], data.drop(index=27), data.iloc[::-1],
                    data.assign(demand=np.nan), data.assign(demand=-1)):
            with self.assertRaises(ValueError):
                historical_radius(bad)


if __name__ == "__main__":
    unittest.main()

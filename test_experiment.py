import unittest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal
from experiment import HORIZON, backtest, evaluate_holdout, make_data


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


if __name__ == "__main__":
    unittest.main()

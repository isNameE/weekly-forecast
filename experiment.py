"""Twenty-eight-day forecasting with strictly chronological evaluation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

SEED = 408
HORIZON = 28


def make_data(seed=SEED, days=364):
    rng = np.random.default_rng(seed)
    date = pd.date_range("2025-01-06", periods=days, freq="D")
    elapsed = np.arange(days)
    week = np.array([4, 1, 0, -1, 8, 24, 19])
    # Trend, weekly variation, a change in growth and synthetic one-day shocks.
    demand = (95 + .19 * elapsed + .09 * np.maximum(elapsed - 145, 0)
              + week[date.dayofweek] + rng.normal(0, 5, days)
              + rng.binomial(1, .035, days) * rng.integers(10, 32, days))
    return pd.DataFrame({"date": date, "demand": np.rint(demand).astype(int)})


def features(date, origin):
    """Features known in advance, so no test target can enter the model."""
    weekday = date.dt.dayofweek.to_numpy()
    elapsed = (date - origin).dt.days.to_numpy() / 30
    return np.column_stack((elapsed, np.eye(7)[weekday, 1:]))


def fit_forecasts(train, future_dates):
    if len(train) < 14:
        raise ValueError("need at least two weeks of history")
    origin = train.date.iloc[0]
    model = Ridge(alpha=1.0).fit(features(train.date, origin), train.demand)
    estimates = model.predict(features(future_dates, origin))
    baseline = np.resize(train.demand.iloc[-7:].to_numpy(), len(future_dates))
    return pd.DataFrame({"date": future_dates.to_numpy(), "seasonal_naive": baseline,
                         "ridge_calendar": np.maximum(estimates, 0)})


def evaluate_holdout(data, horizon=HORIZON):
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if len(data) < horizon + 14:
        raise ValueError("history plus holdout too short")
    train, test = data.iloc[:-horizon], data.iloc[-horizon:]
    forecast = fit_forecasts(train, test.date).assign(actual=test.demand.to_numpy())
    rows = []
    for model in ("seasonal_naive", "ridge_calendar"):
        rows.append((model, mean_absolute_error(forecast.actual, forecast[model]),
                     root_mean_squared_error(forecast.actual, forecast[model])))
    metrics = pd.DataFrame(rows, columns=["model", "mae", "rmse"]).set_index("model")
    return metrics, forecast


def backtest(data):
    """Earlier, disjoint 28-day windows; final holdout is not reused here."""
    rows = []
    for offset in (3 * HORIZON, 2 * HORIZON, HORIZON):
        metrics, forecast = evaluate_holdout(data.iloc[:-offset])
        rows.append(metrics.reset_index().assign(start=forecast.date.iloc[0],
                                                  end=forecast.date.iloc[-1]))
    return pd.concat(rows, ignore_index=True)


def draw(data, forecast):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(data.date.iloc[-70:], data.demand.iloc[-70:], label="Observed", color="#273242")
    ax.axvline(forecast.date.iloc[0], color="grey", ls=":", label="Holdout begins")
    for col in ("seasonal_naive", "ridge_calendar"):
        ax.plot(forecast.date, forecast[col], label=col)
    ax.set(xlabel="Date", ylabel="Daily demand", title="Fixed 28-day holdout")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = make_data()
    metrics, forecast = evaluate_holdout(data)
    earlier = backtest(data)
    data.to_csv(args.out / "synthetic_demand.csv", index=False)
    forecast.to_csv(args.out / "holdout_predictions.csv", index=False)
    metrics.to_csv(args.out / "metrics.csv")
    earlier.to_csv(args.out / "backtest.csv", index=False)
    print(f"holdout: {forecast.date.iloc[0].date()} to {forecast.date.iloc[-1].date()}")
    print(metrics.round(4).to_string())
    print("\nEarlier windows (mean error):")
    print(earlier.groupby("model")[["mae", "rmse"]].mean().round(4).to_string())
    draw(data, forecast).savefig(args.out / "forecast.png", dpi=150)


if __name__ == "__main__":
    main()

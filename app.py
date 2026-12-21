"""Compare a weekday-plus-linear-trend forecast against a one-week seasonal naive baseline."""
import math
import sys


def forecast(hist, horizon):
    if len(hist) < 14 or horizon < 1 or not all(map(math.isfinite, hist)):
        raise ValueError("expected at least two complete weeks, finite values and a positive horizon")
    # Difference to 7 days ago cancels fixed weekly effects.
    slope = sum(hist[i] - hist[i-7] for i in range(7, len(hist))) / (7 * (len(hist)-7))
    residual = [[] for _ in range(7)]
    for t, y in enumerate(hist):
        residual[t % 7].append(y - slope*t)
    return [slope*t + sum(residual[t%7]) / len(residual[t%7])
            for t in range(len(hist), len(hist) + horizon)]


def evaluate(data, n=7):
    if not 0 < n <= len(data)-14:
        raise ValueError("holdout leaves too little training data")
    hist, truth = data[:-n], data[-n:]
    preds = forecast(hist, n)
    base = [hist[-7+i%7] for i in range(n)]
    return tuple(sum(abs(t-p) for t,p in zip(truth, v))/n for v in [preds, base])


def series(n):
    offsets = [0, 2, 3, -1, 4, 8, -2]
    return [100 + t*2 + offsets[t%7] for t in range(n)]


if __name__ == "__main__":
    if "--check" in sys.argv:
        assert forecast([5]*14, 8) == [5]*8
        assert all(abs(p-t)<1e-9 for p,t in zip(forecast(series(25), 14), series(39)[25:]))
        assert evaluate(series(42)) == (0.0,14.0)
        for hist,n in [([1]*13,1), ([float('nan')]*14,7), ([3]*14,0)]:
            try: forecast(hist,n)
            except ValueError: pass
            else: raise AssertionError("validation")
        print("OK: six checks")
    else:
        model, baseline = evaluate(series(42))
        print(f"7-day holdout MAE | weekday+trend={model:.2f}, baseline={baseline:.2f}")

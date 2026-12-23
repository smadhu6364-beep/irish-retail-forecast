"""Rolling-origin back-test: stand at each of the last N month-ends, forecast
1-3 months ahead using only data known then, and score against what the CSO
later published.

MASE < 1 means better than the seasonal-naive benchmark's in-sample error.
Coverage = share of actuals inside the 95% interval (should be near 95%).
"""
import numpy as np
import pandas as pd
from models import MODELS


def mase_scale(train: pd.Series) -> float:
    return float(np.mean(np.abs(train.diff(12).dropna())))


def rolling_backtest(y: pd.Series, origins: int = 18, horizon: int = 3, models=MODELS) -> pd.DataFrame:
    rows = []
    n = len(y)
    for o in range(n - origins - horizon + 1, n - horizon + 1):
        train, test = y.iloc[:o], y.iloc[o:o + horizon]
        scale = mase_scale(train)
        for name, f in models.items():
            fc = f(train, horizon)
            for i, (t, actual) in enumerate(test.items()):
                p = fc.loc[t]
                rows.append({"origin": train.index[-1], "target": t, "h": i + 1, "model": name,
                             "actual": actual, "forecast": p["point"],
                             "abs_err": abs(actual - p["point"]),
                             "ape": abs(actual - p["point"]) / actual * 100,
                             "scaled_err": abs(actual - p["point"]) / scale,
                             "inside": bool(p["lo"] <= actual <= p["hi"])})
    return pd.DataFrame(rows)


def summarise(bt: pd.DataFrame) -> pd.DataFrame:
    return (bt.groupby("model")
              .agg(MASE=("scaled_err", "mean"), MAPE=("ape", "mean"), coverage=("inside", "mean"), n=("ape", "size"))
              .assign(coverage=lambda d: (d.coverage * 100).round(1), MASE=lambda d: d.MASE.round(3),
                      MAPE=lambda d: d.MAPE.round(2))
              .sort_values("MASE"))
